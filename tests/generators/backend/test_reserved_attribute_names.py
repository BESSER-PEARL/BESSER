"""A model attribute named like a name SQLAlchemy's declarative base keeps for itself.

Campaign runs b05-n1 and b15-n1 (a quiz app) modelled ``Question.metadata``. The generated
``sql_alchemy.py`` mapped it as ``metadata: Mapped_[...]``, which SQLAlchemy 2.0.x refuses
("Attribute name 'metadata' is reserved when using the Declarative API": the backend does not
start) and 2.1 accepts with an SAWarning; ``registry`` gets the same warning on 2.1. The app's
requirements allow 2.0.

The mapped attribute now takes a trailing underscore, while the column and every name the API
reads or answers with stay the model's. These tests turn SAWarning into an error, so they fail on
2.1 too when the old mapping comes back.
"""
import json
import subprocess
import sys
import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, Constraint, DomainModel, Generalization, IntegerType,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.ocl_invariants import collect_invariants
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.generators.sql_alchemy.sql_alchemy_generator import orm_attribute_names


def _quiz_model() -> DomainModel:
    """The quiz of b05-n1 (``Question.metadata``), with the reserved names on a subclass's parent,
    on a class linked N:M and on an association class, and an OCL rule that reads one."""
    topic = Class(name="Topic", attributes={Property(name="title", type=StringType)})
    question = Class(name="Question", attributes={
        Property(name="text", type=StringType),
        Property(name="metadata", type=StringType, is_optional=True),
        Property(name="registry", type=StringType)})
    multi = Class(name="MultiQuestion", attributes={Property(name="choices", type=IntegerType)})
    tag = Class(name="Tag", attributes={Property(name="name", type=StringType),
                                        Property(name="metadata", type=StringType, is_optional=True)})
    student = Class(name="Student", attributes={Property(name="name", type=StringType)})
    filing = BinaryAssociation(name="Filing", ends={
        Property(name="topic", type=topic, multiplicity=Multiplicity(0, 1)),
        Property(name="questions", type=question, multiplicity=Multiplicity(0, "*"))})
    tagging = BinaryAssociation(name="Tagging", ends={
        Property(name="tags", type=tag, multiplicity=Multiplicity(0, "*")),
        Property(name="taggedQuestions", type=question, multiplicity=Multiplicity(0, "*"))})
    answering = BinaryAssociation(name="Answering", ends={
        Property(name="answeredBy", type=student, multiplicity=Multiplicity(0, "*")),
        Property(name="answered", type=question, multiplicity=Multiplicity(0, "*"))})
    answer = AssociationClass(name="Answer", association=answering, attributes={
        Property(name="metadata", type=StringType, is_optional=True),
        Property(name="score", type=IntegerType)})
    rule = Constraint(name="OneQuestionPerMetadata", context=topic, language="OCL",
                      expression="context Topic inv OneQuestionPerMetadata: self.questions->isUnique(metadata)")
    return DomainModel(name="Quiz", types={topic, question, multi, tag, student, answer},
                       associations={filing, tagging, answering},
                       generalizations={Generalization(general=question, specific=multi)},
                       constraints={rule})


def _run(folder, script: str) -> dict:
    """Run ``script`` in the generated folder with SQLAlchemy's warnings raised as errors."""
    preamble = textwrap.dedent("""
        import json
        import warnings
        from sqlalchemy.exc import SAWarning
        warnings.filterwarnings("error", message=".*reserved", category=SAWarning)
    """)
    result = subprocess.run([sys.executable, "-c", preamble + textwrap.dedent(script)], cwd=str(folder),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_reserved_names_get_a_suffix_that_no_other_name_uses():
    model = _quiz_model()
    assert orm_attribute_names(model) == {"metadata": "metadata_", "registry": "registry_"}
    question = next(c for c in model.get_classes() if c.name == "Question")
    question.add_attribute(Property(name="metadata_", type=StringType, is_optional=True))
    assert orm_attribute_names(model)["metadata"] == "metadata__"


def test_the_orm_module_maps_the_columns_under_their_model_names(tmp_path):
    SQLAlchemyGenerator(_quiz_model(), output_dir=str(tmp_path)).generate()
    found = _run(tmp_path, """
        import sql_alchemy as m
        print(json.dumps({name: [column.name for column in getattr(m, name).__table__.columns]
                          for name in ("Question", "Tag", "Answer")}))
    """)
    assert "metadata" in found["Question"] and "registry" in found["Question"]
    assert "metadata" in found["Tag"] and "metadata" in found["Answer"]


def test_a_reserved_primary_key_and_an_abstract_parent_map(tmp_path):
    """A reserved name as the primary key of a class associated with itself (``remote_side`` and the
    foreign key name it), and on an abstract class without a table, whose columns its children get."""
    item = Class(name="Item", is_abstract=True, attributes={Property(name="registry", type=StringType)})
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    entry = Class(name="Entry", attributes={Property(name="metadata", type=StringType, is_id=True)})
    tree = BinaryAssociation(name="Tree", ends={
        Property(name="parent", type=entry, multiplicity=Multiplicity(0, 1)),
        Property(name="children", type=entry, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel(name="Shapes", types={item, book, entry}, associations={tree},
                        generalizations={Generalization(general=item, specific=book)})
    SQLAlchemyGenerator(model, output_dir=str(tmp_path)).generate()
    found = _run(tmp_path, """
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        import sql_alchemy as m

        engine = create_engine("sqlite://")
        m.Base.metadata.create_all(engine)
        with Session(engine) as session:
            session.add_all([m.Entry(metadata_="root"), m.Entry(metadata_="kid", parent_id="root"),
                             m.Book(title="Dune", registry_="r1")])
            session.commit()
            print(json.dumps({"parent": session.get(m.Entry, "kid").parent.metadata_,
                              "book": sorted(c.name for c in m.Book.__table__.columns),
                              "registry": session.query(m.Book).one().registry_}))
    """)
    assert found == {"parent": "root", "book": ["id", "registry", "title"], "registry": "r1"}


def test_ocl_rules_read_the_mapped_attribute():
    invariant, = collect_invariants(_quiz_model())
    assert invariant["python"] == "_is_unique(_coll(_nav(obj, 'questions')), 'metadata_')"


def test_every_route_reads_and_answers_with_the_model_names(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    BackendGenerator(_quiz_model(), output_dir=str(tmp_path)).generate()
    found = _run(tmp_path, """
        import main_api
        from fastapi.testclient import TestClient

        client = TestClient(main_api.app, raise_server_exceptions=False)
        answers, failures = [], []

        def call(method, path, body=None, expect=200):
            response = client.request(method, path, json=body)
            if response.status_code != expect:
                failures.append(f"{method} {path}: {response.status_code} {response.text[:300]}")
                return None
            answers.append(response.json())
            return response.json()

        def created(path, body):  # a create answers {"<class>": record, "<end>_ids": [...]}
            return call("POST", path, body)[path.strip("/")]["id"]

        topic = created("/topic/", {"title": "Rivers"})
        student = created("/student/", {"name": "Ana"})
        tag = created("/tag/", {"name": "geo", "metadata": "tag-meta"})
        q1 = created("/question/", {"text": "Longest?", "metadata": "m1", "registry": "r1", "topic": topic,
                                    "tags": [tag], "answeredBy": [{"target": student, "metadata": "a1", "score": 3}]})
        created("/multiquestion/", {"text": "Pick", "metadata": "m2", "registry": "r2", "choices": 4, "topic": topic})
        call("POST", "/question/bulk/", [{"text": "Bulk", "metadata": "m3", "registry": "r3"}])
        q3 = next(q["id"] for q in call("GET", "/question/") if q["text"] == "Bulk")
        call("POST", f"/question/{q3}/answeredBy/{student}/", {"metadata": "a3", "score": 1})
        call("PUT", f"/question/{q1}/", {"text": "Longest?", "metadata": "m1b", "registry": "r1b", "topic": topic})
        call("PUT", f"/answer/{q1}/{student}/", {"metadata": "a1b", "score": 5, "answered": q1, "answeredBy": student})
        # The topic's rule reads Question.metadata: a second "m1b" in it is refused at commit.
        call("POST", "/question/", {"text": "Again", "metadata": "m1b", "registry": "r", "topic": topic}, expect=422)
        for path in ("/question/", "/question/?detailed=true", f"/question/{q1}/", "/question/paginated/",
                     "/question/paginated/?detailed=true", "/multiquestion/?detailed=true",
                     "/topic/?detailed=true", f"/topic/{topic}/questions/", "/tag/?detailed=true",
                     f"/tag/{tag}/taggedQuestions/", f"/question/{q1}/tags/", f"/question/{q1}/answeredBy/",
                     f"/student/{student}/answered/", "/student/?detailed=true", "/answer/",
                     f"/answer/{q1}/{student}/"):
            call("GET", path)
        searched = call("GET", "/question/search/?metadata=m1b")
        answer_searched = call("GET", "/answer/search/?metadata=a3")
        one = call("GET", f"/question/{q1}/")["question"]
        deleted = call("DELETE", f"/question/{q3}/")

        def keys(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    yield key
                    yield from keys(item)
            elif isinstance(value, list):
                for item in value:
                    yield from keys(item)

        print(json.dumps({
            "failures": failures,
            "suffixed": sorted({key for answer in answers for key in keys(answer) if key.endswith("_")
                                and key.rstrip("_") in ("metadata", "registry")}),
            "one": {key: one[key] for key in ("metadata", "registry")},
            "searched": [q["id"] for q in searched],
            "answer_searched": [a.get("metadata") for a in answer_searched],
            "deleted": deleted.get("metadata"),
            "answers": sorted(a["metadata"] for a in call("GET", "/answer/")),
        }))
    """)
    assert found["failures"] == []
    assert found["suffixed"] == []
    assert found["one"] == {"metadata": "m1b", "registry": "r1b"}
    assert len(found["searched"]) == 1
    assert found["answer_searched"] == ["a3"]
    assert found["deleted"] == "m3"
    assert found["answers"] == ["a1b"]
