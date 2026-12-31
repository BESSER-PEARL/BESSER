"""generator_probes: the generated files are read as text and never run; what a generator drops is its own finding."""

from pathlib import Path

from besser.BUML.notations.db_to_buml import db_to_buml
from besser.BUML.notations.db_to_buml.attribution import GENERATOR, attribute
from besser.BUML.notations.db_to_buml.features import (
    COMPATIBLE, INCLUDES, NOT_REACHED, REQUIRES_UPDATE, AUTO_INCREMENT, CHECK, ENUM,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import generator_probes as probes
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_assessment import (
    SQL_PATH, assess_import,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_reverse import regenerated_schema

RICH = Path(__file__).parents[3] / "BUML" / "notations" / "db_to_buml" / "rich_library.sql"

ORM_ID = "class book(Base):\n    id: Mapped_[int] = mapped_column(Integer_, primary_key=True{extra})\n"


def _item(feature, name, table="book"):
    return probes._Item(feature, f"{table}.{name}", table, name, "src", "model")


def _hit(feature, name, text, kind):
    return probes._READERS[kind](_item(feature, name), "file.py", text)


def test_an_orm_primary_key_that_is_not_marked_auto_is_not_an_auto_increment():
    assert _hit(AUTO_INCREMENT, "id", ORM_ID.format(extra=""), "orm").carried
    assert not _hit(AUTO_INCREMENT, "id", ORM_ID.format(extra=", autoincrement=False"), "orm").carried


def test_a_pydantic_id_the_caller_must_supply_is_not_an_auto_increment():
    required = "class book(BaseModel):\n    id: int  # the id\n"
    optional = "class book(BaseModel):\n    id: Optional[int] = None\n"
    assert not _hit(AUTO_INCREMENT, "id", required, "schema").carried
    assert _hit(AUTO_INCREMENT, "id", optional, "schema").carried


def test_an_enum_is_carried_only_when_the_field_is_typed_by_an_enum_class():
    typed = "class book_status(enum.Enum):\n    draft = 'draft'\n\nclass book(BaseModel):\n    status: book_status\n"
    plain = "class book(BaseModel):\n    status: str\n"
    assert _hit(ENUM, "status", typed, "schema").carried
    assert not _hit(ENUM, "status", plain, "schema").carried


def test_a_check_is_carried_only_when_the_output_has_a_rule_named_after_it():
    orm = "class book(Base):\n    __table_args__ = (CheckConstraint('price >= 0', name='ck_price'),)\n"
    assert _hit(CHECK, "ck_price", orm, "orm").carried
    assert not _hit(CHECK, "ck_price", "class book(Base):\n    pass\n", "orm").carried


def test_a_file_that_was_not_written_is_a_loss_not_a_pass():
    hits = probes.probe_files([_item(ENUM, "status")], {}, (("sql_alchemy.py", "orm"),))
    assert [hit.carried for hit in hits[(ENUM, "book.status")]] == [False]


def test_the_imported_rich_schema_is_assessed_from_the_generated_files():
    assessment = assess_import(db_to_buml(RICH.read_text(encoding="utf-8"), kind="ddl", dialect="mysql"))
    statuses = {key: part.status for key, part in assessment.parts.items()}
    # the generator that writes the file owns the loss: Pydantic numbers the rows itself, SQLAlchemy has no CHECK
    assert statuses["pydantic"] == REQUIRES_UPDATE and AUTO_INCREMENT in assessment.parts["pydantic"].reason
    assert statuses["sqlalchemy"] == REQUIRES_UPDATE and CHECK in assessment.parts["sqlalchemy"].reason
    # a feature lost before a part never reached it: the part is judged on what did, and lists the rest
    assert assessment.parts["traceability"].status == COMPATIBLE
    assert "VIEW" in assessment.parts["traceability"].not_reached
    assert assessment.parts["web_app"].cells["VIEW"].status == NOT_REACHED
    assert "VIEW" not in assessment.untested_features  # an unreached feature is not an untested one


def test_a_generator_that_includes_others_is_not_charged_with_their_files():
    result = db_to_buml(RICH.read_text(encoding="utf-8"), kind="ddl", dialect="mysql")
    assessment = assess_import(result)
    uses = {"rest_api": ("pydantic",), "backend": ("sqlalchemy", "pydantic", "rest_api"), "web_app": ("backend",)}
    for key, used in uses.items():
        part = assessment.parts[key]
        # the Pydantic file's AUTO_INCREMENT is Pydantic's: nothing of it is the includer's requirement
        assert part.uses == used and part.requires == (), key
        assert part.status == INCLUDES and "its own files are not read" in part.reason, key  # not a gap, and it says why
        assert "VIEW" not in assessment.untested_features
    attribution = observe_for(result)
    owners = {finding.generator for finding in attribution.findings if finding.owner == GENERATOR}
    assert owners <= {"sql", "sqlalchemy", "pydantic"}  # only generators that write a probed file own a finding


def test_a_generator_that_includes_others_is_not_run(monkeypatch):
    ran = []
    monkeypatch.setattr(probes, "_run", lambda generator_id, model, output: ran.append(generator_id))
    observe_for(db_to_buml(RICH.read_text(encoding="utf-8"), kind="ddl", dialect="mysql"))
    assert sorted(ran) == ["pydantic", "sqlalchemy"]  # the files are read once, under the id of their writer


def observe_for(result):
    attribution = attribute(result.snapshot, result.model, result.deviations, regenerated_schema(result.model))
    return probes.observe_generators(result.snapshot, result.model, attribution, SQL_PATH)
