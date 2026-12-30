"""Python code and CSV files read as class diagrams: what the source states is in the model, or a message names it."""

import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, IntegerType, Multiplicity,
    Property, StringType,
)
from besser.BUML.notations.ocl import parse_ocl
from besser.cli.importing import import_format, import_models
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.sql import SQLGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import analyze_repository

MANY = 9999
PYDANTIC = "from typing import *\nfrom pydantic import BaseModel, Field\n"
SQLALCHEMY = "from typing import *\nfrom sqlalchemy import *\nfrom sqlalchemy.orm import *\n"
DJANGO = "from django.db import models\n"


def _write(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content), encoding="utf-8")


def _read(root, files):
    _write(root, files)
    analysis, model = analyze_repository(str(root))
    return model, analysis.left_out


def _attributes(model, name):
    return {attribute.name: (attribute.type.name, attribute.multiplicity.min, attribute.multiplicity.max)
            for attribute in model.get_class_by_name(name).attributes}


def _ends(model):
    return {frozenset((end.name, end.type.name, end.multiplicity.max) for end in association.ends)
            for association in model.associations}


# -- lists ---------------------------------------------------------------------------------------------------------


def test_the_lists_of_pydantic_classes_hold_several_values(tmp_path):
    """Each was read as one value, without a message."""
    model, left_out = _read(tmp_path, {"m.py": PYDANTIC + textwrap.dedent('''
        class Book(BaseModel):
            tags: List[str]
            quoted: "Optional[list[int]]" = None
            some: List[int] = Field(min_length=1, max_length=3)
            words: Annotated[Set[str], Field(max_length=4)] = []
            pairs: tuple[str, ...] = ()
            counts: Dict[str, int]
            place: tuple[int, str]
            grid: List[List[float]]
    ''')})
    assert _attributes(model, "Book") == {
        "tags": ("str", 0, MANY), "quoted": ("int", 0, MANY), "some": ("int", 1, 3), "words": ("str", 0, 4),
        "pairs": ("str", 0, MANY), "counts": ("str", 1, 1), "place": ("str", 1, 1), "grid": ("str", 0, MANY)}
    assert left_out == ["types the model does not have became text: "
                        "Book.counts (Dict), Book.place (tuple), Book.grid (List)"]


def test_the_lists_of_typed_columns_hold_several_values(tmp_path):
    model, left_out = _read(tmp_path, {"m.py": SQLALCHEMY + textwrap.dedent('''
        class Book(Base):
            __tablename__ = "book"
            id: Mapped[int] = mapped_column(primary_key=True)
            tags: Mapped[list[str]] = mapped_column(JSON, default=list)
            years: Mapped[Optional[List[int]]] = mapped_column(ARRAY(Integer))
            rooms: Mapped[List[int]] = mapped_column(ARRAY(Integer))
            counts: Mapped[Dict[str, int]] = mapped_column(JSON)

        class Room(Base):
            __tablename__ = "room"
            id: Mapped[int] = mapped_column(primary_key=True)
            name: Mapped[str]
    ''')})
    assert _attributes(model, "Book") == {"tags": ("str", 0, MANY), "years": ("int", 0, MANY),
                                          "rooms": ("int", 0, MANY), "counts": ("str", 1, 1)}
    assert left_out == ["types the model does not have became text: Book.counts (Dict)"]


# -- BESSER's own output -------------------------------------------------------------------------------------------


def _library(*attributes):
    library = Class("Library", {Property("name", StringType), Property("address", StringType)})
    book = Class("Book", {Property("title", StringType), Property("pages", IntegerType), Property("release", DateType),
                          *attributes})
    author = Class("Author", {Property("name", StringType), Property("email", StringType)})
    enumerations = {attribute.type for attribute in attributes if isinstance(attribute.type, Enumeration)}
    return DomainModel("Library_model", {library, book, author, *enumerations}, {
        BinaryAssociation("lib_book_assoc", {Property("locatedIn", library, multiplicity=Multiplicity(1, 1)),
                                             Property("has", book, multiplicity=Multiplicity(0, "*"))}),
        BinaryAssociation("book_author_assoc", {Property("publishes", book, multiplicity=Multiplicity(0, "*")),
                                                Property("writtenBy", author, multiplicity=Multiplicity(1, "*"))})})


@pytest.mark.parametrize("generator", [SQLAlchemyGenerator, PydanticGenerator])
def test_the_library_example_comes_back_from_the_code_besser_generates(tmp_path, generator):
    """From the Pydantic classes, the ids and both ends of the many-to-many came back as numbers of the classes."""
    genre = Enumeration("Genre", {EnumerationLiteral("NOVEL"), EnumerationLiteral("POEM")})
    model = _library(Property("tags", StringType, multiplicity=Multiplicity(0, "*")),
                     Property("genres", genre, multiplicity=Multiplicity(1, "*")))
    generator(model, output_dir=str(tmp_path)).generate()
    analysis, read = analyze_repository(str(tmp_path))
    names = {"Library", "Book", "Author"}
    assert {cls.name for cls in read.get_classes()} == names
    assert {name: _attributes(read, name) for name in names} == {name: _attributes(model, name) for name in names}
    assert _ends(read) == _ends(model)
    assert not any("Book.tags" in message for message in analysis.left_out)


def test_the_library_example_comes_back_from_the_sql_besser_generates(tmp_path):
    pytest.importorskip("sqlglot")
    from besser.BUML.notations.sql import read_sql

    model = _library()
    SQLGenerator(model, output_dir=str(tmp_path)).generate()
    read, left_out = read_sql((tmp_path / "tables_sqlite.sql").read_text(encoding="utf-8"))
    assert {cls.name: _attributes(read, cls.name) for cls in read.get_classes()} == {
        cls.name: _attributes(model, cls.name) for cls in model.get_classes()}
    # A table does not say what its rows are called at the other end, only how many there are.
    assert {frozenset((type_, most) for _, type_, most in ends) for ends in _ends(read)} == {
        frozenset((type_, most) for _, type_, most in ends) for ends in _ends(model)}
    assert left_out == []


def test_a_list_of_keys_gets_its_class_from_the_other_end_only_when_that_is_certain(tmp_path):
    def classes(**fields):
        return {"m.py": PYDANTIC + "".join(
            f"class {name}(BaseModel):\n    title: str\n    {field}: List[int]  # N:M Relationship\n"
            for name, field in fields.items())}

    model, left_out = _read(tmp_path / "named", classes(Book="writtenBy", Author="books"))
    assert _ends(model) == {frozenset({("writtenBy", "Author", MANY), ("books", "Book", MANY)})} and left_out == []
    model, left_out = _read(tmp_path / "open", classes(Book="writtenBy", Author="wrote", Team="has", Player="plays"))
    assert _ends(model) == set()
    assert left_out == ["links to a class the code does not name were read as lists of keys: "
                        "Book.writtenBy, Author.wrote, Team.has, Player.plays"]
    model, left_out = _read(tmp_path / "numbers", {"m.py": PYDANTIC + "class Exam(BaseModel):\n    scores: List[int]\n"
                                                   "class Person(BaseModel):\n    lucky: List[int]\n"})
    assert _ends(model) == set() and _attributes(model, "Exam") == {"scores": ("int", 0, MANY)}


# -- unique columns ------------------------------------------------------------------------------------------------


def test_a_unique_column_named_like_a_word_of_ocl_has_a_rule_that_is_read(tmp_path):
    """``isUnique(date)`` is no OCL: ``besser validate`` failed on the imported model."""
    model, left_out = _read(tmp_path, {"m.py": DJANGO + textwrap.dedent('''
        class Report(models.Model):
            date = models.DateField(unique=True)
            size = models.IntegerField(unique=True)
            code = models.CharField(max_length=9, unique=True)
            null = models.IntegerField(unique=True)
    ''')})
    read = [parse_ocl(rule.expression, model).ast.arguments for rule in model.constraints]
    assert {attribute.name for (attribute,) in read} == {"date", "size", "code"}
    assert model.validate(raise_exception=False)["errors"] == []
    assert left_out == ["unique columns were left out, OCL cannot read the name of the column or its class: "
                        "Report.null"]


# -- classes -------------------------------------------------------------------------------------------------------


def test_a_table_with_only_the_columns_of_its_mixins_is_a_class(tmp_path):
    """It was not in the model, and the key to it stayed a plain attribute."""
    model, _ = _read(tmp_path, {"mixins.py": SQLALCHEMY + textwrap.dedent('''
        class Key:
            id = Column(Integer, primary_key=True)

        class Named:
            name = Column(String)

        class KeyAndName(Key, Named):
            pass
    '''), "models.py": SQLALCHEMY + textwrap.dedent('''
        class Status(Base, KeyAndName):
            __tablename__ = "statuses"

        class Task(Base, Key):
            __tablename__ = "tasks"
            title = Column(String)
            status_id = Column(ForeignKey("statuses.id"))
            __mapper_args__ = {"polymorphic_on": title}

        class Chore(Task):
            __mapper_args__ = {"polymorphic_identity": "chore"}
    ''')})
    assert {cls.name for cls in model.get_classes()} == {"Status", "Task", "Chore"}
    assert set(_attributes(model, "Status")) == {"name"} and _attributes(model, "Chore") == {}
    assert [parent.name for parent in model.get_class_by_name("Chore").parents()] == ["Task"]
    assert _ends(model) == {frozenset({("status", "Status", 1), ("tasks", "Task", MANY)})}


def test_a_django_model_with_only_the_fields_of_its_base_is_a_class_but_a_proxy_is_not(tmp_path):
    model, _ = _read(tmp_path, {"models.py": DJANGO + textwrap.dedent('''
        class Named(models.Model):
            name = models.CharField(max_length=9)
            class Meta:
                abstract = True

        class Genre(Named):
            pass

        class Subgenre(Genre):
            pass

        class SortedGenre(Genre):
            class Meta:
                proxy = True

        class Book(models.Model):
            genre = models.ForeignKey(Genre, on_delete=models.PROTECT)
    ''')})
    assert {cls.name for cls in model.get_classes()} == {"Genre", "Subgenre", "Book"}
    assert set(_attributes(model, "Genre")) == {"name"}
    assert _ends(model) == {frozenset({("genre", "Genre", 1), ("books", "Book", MANY)})}


def test_a_schema_is_no_subclass_of_the_table_that_has_the_name_of_its_base(tmp_path):
    model, _ = _read(tmp_path, {
        "models.py": SQLALCHEMY + "class Book(Base):\n    __tablename__ = 'book'\n    title = Column(String)\n",
        "schemas.py": PYDANTIC + "class Book(BaseModel):\n    title: str\nclass BookOut(Book):\n    pass\n"})
    assert {cls.name for cls in model.get_classes()} == {"Book"}


def test_a_schema_without_fields_of_its_own_is_named(tmp_path):
    model, left_out = _read(tmp_path, {
        "m.py": PYDANTIC + "class Base(BaseModel):\n    title: str\nclass Create(Base):\n    pass\n"})
    assert {cls.name for cls in model.get_classes()} == {"Base"}
    assert left_out == ["classes without fields of their own were left out: Create (m.py)"]


def test_a_second_class_of_the_same_name_is_named(tmp_path):
    model, left_out = _read(tmp_path, {
        "blog/models.py": DJANGO + "class Comment(models.Model):\n    text = models.TextField()\n"
                                   "    likes = models.IntegerField()\n",
        "shop/models.py": DJANGO + "class Comment(models.Model):\n    stars = models.IntegerField()\n"})
    assert set(_attributes(model, "Comment")) == {"text", "likes"}
    assert left_out == ["classes were left out, another class of the same name was read: Comment (shop/models.py)"]


# -- CSV -----------------------------------------------------------------------------------------------------------


def test_a_csv_file_with_a_header_row_only_is_a_class_and_an_empty_one_is_named(tmp_path):
    """Neither was mentioned, and ``author_id`` stayed a number."""
    _write(tmp_path, {"author.csv": "id,name\n", "book.csv": "id,title,author_id\n1,X,2\n", "shelf.csv": ""})
    loaded, warnings = import_models(import_format("csv"), [str(tmp_path / f"{name}.csv")
                                                            for name in ("author", "book", "shelf")])
    model = loaded.models[0].model
    assert _attributes(model, "author") == {"id": ("int", 1, 1), "name": ("str", 1, 1)}
    assert set(_attributes(model, "book")) == {"id", "title"} and len(model.associations) == 1
    assert warnings == ["author.csv has no data rows: the types of its columns are not known, keys were read as numbers "
                        "and the others as text", "shelf.csv is empty, no class was made of it"]
