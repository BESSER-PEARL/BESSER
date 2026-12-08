"""Classes and enumeration literals named "..." are hidden elements of the editor's diagram.

Generators ignore them: for a model with placeholders, every generator writes exactly what it writes
for the same model without them (``DomainModel.without_placeholders``), and the model it was given
is left as it was.
"""
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import Table
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization, IntegerType,
    Multiplicity, PLACEHOLDER_NAME, Property, StringType,
)
from besser.generators.alloy import AlloyGenerator
from besser.generators.backend import BackendGenerator
from besser.generators.django import DjangoGenerator
from besser.generators.java_classes import JavaGenerator
from besser.generators.json import JSONSchemaGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.python_classes import PythonGenerator
from besser.generators.rdf import RDFGenerator
from besser.generators.react import ReactGenerator
from besser.generators.rest_api import RESTAPIGenerator
from besser.generators.spring import SpringBackendGenerator
from besser.generators.sql import SQLGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.generators.supabase import SupabaseGenerator
from besser.generators.testgen import TestCaseGenerator
from besser.generators.web_app import WebAppGenerator

_EPOCH = datetime(2026, 1, 1)


def _ts(tick: int) -> datetime:
    """Explicit timestamps: declaration order does not depend on which elements are built."""
    return _EPOCH + timedelta(seconds=tick)


def build_model(with_placeholders: bool) -> DomainModel:
    """Person <- Employee (<- "..."), Department (-> "..."), Status {OPEN, CLOSED, "..."}.

    Both variants give every real element the same id and timestamp, so any difference between
    their output comes from the placeholders.
    """
    status_literals = {
        EnumerationLiteral(name="OPEN", timestamp=_ts(1), id="lit-open"),
        EnumerationLiteral(name="CLOSED", timestamp=_ts(2), id="lit-closed"),
    }
    if with_placeholders:
        status_literals.add(EnumerationLiteral(name=PLACEHOLDER_NAME, timestamp=_ts(3), id="lit-hidden"))
    status = Enumeration(name="Status", literals=status_literals, timestamp=_ts(4), id="enum-status")

    person = Class(name="Person", timestamp=_ts(10), id="cls-person", attributes={
        Property(name="name", type=StringType, timestamp=_ts(11), id="attr-name"),
        Property(name="age", type=IntegerType, timestamp=_ts(12), id="attr-age"),
        Property(name="status", type=status, timestamp=_ts(13), id="attr-status"),
    })
    employee = Class(name="Employee", timestamp=_ts(20), id="cls-employee", attributes={
        Property(name="salary", type=IntegerType, timestamp=_ts(21), id="attr-salary"),
    })
    department = Class(name="Department", timestamp=_ts(30), id="cls-department", attributes={
        Property(name="title", type=StringType, timestamp=_ts(31), id="attr-title"),
    })
    employs = BinaryAssociation(name="employs", timestamp=_ts(40), id="assoc-employs", ends={
        Property(name="department", type=department, multiplicity=Multiplicity(1, 1),
                 timestamp=_ts(41), id="end-department"),
        Property(name="members", type=person, multiplicity=Multiplicity(0, "*"),
                 timestamp=_ts(42), id="end-members"),
    })
    types = {status, person, employee, department}
    associations = {employs}
    generalizations = {Generalization(general=person, specific=employee, timestamp=_ts(50), id="gen-employee")}

    if with_placeholders:
        hidden_employee = Class(name=PLACEHOLDER_NAME, timestamp=_ts(60), id="cls-hidden-1")
        hidden_department = Class(name=PLACEHOLDER_NAME, timestamp=_ts(61), id="cls-hidden-2")
        types |= {hidden_employee, hidden_department}
        generalizations |= {
            Generalization(general=employee, specific=hidden_employee, timestamp=_ts(62), id="gen-hidden-1"),
            Generalization(general=department, specific=hidden_department, timestamp=_ts(63), id="gen-hidden-2"),
        }
        associations |= {BinaryAssociation(name="hides", timestamp=_ts(64), id="assoc-hides", ends={
            Property(name="owner", type=department, multiplicity=Multiplicity(1, 1),
                     timestamp=_ts(65), id="end-owner"),
            Property(name="hidden", type=hidden_department, multiplicity=Multiplicity(0, "*"),
                     timestamp=_ts(66), id="end-hidden"),
        })}
    return DomainModel(name="Company", types=types, associations=associations, generalizations=generalizations)


def _gui_for(model: DomainModel) -> GUIModel:
    person = model.get_class_by_name("Person")
    table = Table(name="PersonTable", title="People", action_buttons=True,
                  data_binding=DataBinding(name="person_binding", domain_concept=person))
    screen = Screen(name="People", description="People screen", view_elements={table}, is_main_page=True)
    return GUIModel(name="CompanyApp", package="com.test.company", versionCode="1", versionName="1.0",
                    modules={Module(name="AppModule", screens={screen})}, description="Company GUI")


# name -> factory(model, output_dir) building the generator
DOMAIN_GENERATORS = {
    "python": lambda m, out: PythonGenerator(m, output_dir=out),
    "pydantic": lambda m, out: PydanticGenerator(m, output_dir=out),
    "sqlalchemy": lambda m, out: SQLAlchemyGenerator(m, output_dir=out),
    "sql": lambda m, out: SQLGenerator(m, output_dir=out),
    "django": lambda m, out: DjangoGenerator(m, project_name="proj", app_name="app", output_dir=out),
    "backend": lambda m, out: BackendGenerator(m, output_dir=out),
    "rest_api": lambda m, out: RESTAPIGenerator(m, output_dir=out),
    "java": lambda m, out: JavaGenerator(m, output_dir=out),
    "spring": lambda m, out: SpringBackendGenerator(m, output_dir=out),
    "jsonschema": lambda m, out: JSONSchemaGenerator(m, output_dir=out),
    "rdf": lambda m, out: RDFGenerator(m, output_dir=out),
    "alloy": lambda m, out: AlloyGenerator(m, output_dir=out),
    "supabase": lambda m, out: SupabaseGenerator(m, output_dir=out),
    "test_case": lambda m, out: TestCaseGenerator(m, output_dir=out),
}

GUI_GENERATORS = {
    "react": lambda m, out: ReactGenerator(m, _gui_for(m), output_dir=out),
    "web_app": lambda m, out: WebAppGenerator(m, _gui_for(m), output_dir=out),
}

ALL_GENERATORS = {**DOMAIN_GENERATORS, **GUI_GENERATORS}


# What a generator makes up on each run, whatever the model: Supabase's migration file name starts with
# the time, and Django's settings carry a random secret key.
_RUN_STAMP = re.compile(r"^(?:.*/)?\d{14}_")
# (single-quoted as Django's template has it, double-quoted when startproject ran `black` on it)
_SECRET_KEY = re.compile(rb"""SECRET_KEY = (?:'[^']*'|"[^"]*")""")


def _stable(path: str) -> str:
    return _RUN_STAMP.sub(lambda match: match.group(0)[:-15], path)


def _tree(folder: Path) -> dict[str, bytes]:
    return {_stable(str(p.relative_to(folder))): _SECRET_KEY.sub(b"SECRET_KEY = ''", p.read_bytes())
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture(autouse=True)
def _one_clock_for_supabase(monkeypatch):
    """The Supabase generator stamps datetime.now() to the second into what it writes: both
    generations of a test read one clock, or they differ whenever they fall on either side of a second."""
    import besser.generators.supabase.supabase_generator as supabase
    now = supabase.datetime.now()
    monkeypatch.setattr(supabase, "datetime", type(
        "_OneClock", (supabase.datetime,), {"now": classmethod(lambda cls, tz=None: now)}))


def _run(name: str, model: DomainModel, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    generator = ALL_GENERATORS[name](model, str(folder))
    generator.generate()
    return generator


@pytest.mark.parametrize("name", sorted(ALL_GENERATORS))
def test_output_is_the_same_as_without_the_placeholders(name, tmp_path):
    _run(name, build_model(False), tmp_path / "reference")
    _run(name, build_model(True), tmp_path / "generated")
    reference, generated = _tree(tmp_path / "reference"), _tree(tmp_path / "generated")

    assert reference, f"{name} wrote nothing"
    assert generated.keys() == reference.keys()
    assert [path for path in reference if generated[path] != reference[path]] == []


@pytest.mark.parametrize("name", sorted(ALL_GENERATORS))
def test_traces_are_the_same_as_without_the_placeholders(name, tmp_path):
    reference = _run(name, build_model(False), tmp_path / "reference").traced_files
    generated = _run(name, build_model(True), tmp_path / "generated").traced_files

    assert {_stable(path): trace for path, trace in generated.items()} == \
        {_stable(path): trace for path, trace in reference.items()}


@pytest.mark.parametrize("name", sorted(ALL_GENERATORS))
def test_the_model_is_given_back_untouched(name, tmp_path):
    model = build_model(True)
    types_before, literals_before = set(model.types), set(model.get_enumerations().pop().literals)

    generator = _run(name, model, tmp_path / "out")

    assert generator.model is model
    assert model.types == types_before
    assert model.get_enumerations().pop().literals == literals_before
    assert len([c for c in model.get_classes() if c.is_placeholder]) == 2
    assert len(model.generalizations) == 3
    assert {a.name for a in model.associations} == {"employs", "hides"}


@pytest.mark.parametrize("name", ["python", "pydantic", "sqlalchemy", "java", "jsonschema", "rdf"])
def test_enumeration_keeps_its_real_literals(name, tmp_path):
    _run(name, build_model(True), tmp_path / "out")
    text = "\n".join(content.decode() for content in _tree(tmp_path / "out").values())

    assert "OPEN" in text and "CLOSED" in text
    assert "Hidden" not in text


def test_gui_generators_see_the_model_without_placeholders_in_every_entry_point(tmp_path):
    reference = tmp_path / "reference"
    generated = tmp_path / "generated"
    for model, folder in ((build_model(False), reference), (build_model(True), generated)):
        WebAppGenerator(model, _gui_for(model), output_dir=str(folder)).generate_model_output()
        ReactGenerator(model, None, output_dir=str(folder / "client")).generate_api_client()

    assert any(path.startswith("client") for path in _tree(generated))
    assert _tree(generated) == _tree(reference)
