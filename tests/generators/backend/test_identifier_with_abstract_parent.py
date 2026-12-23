"""An identifier on an abstract class without associations, or on a class that specializes one.

Such a parent has no table: its columns are copied into the table of each subclass, and it is read as the union
of those tables. The subclass table got two key columns, the identifier and a surrogate ``id`` nothing ever set,
so every create answered 409 (``NOT NULL constraint failed: book.id``).

    Publication (abstract: title)  <|-- Book (pages), Map (scale)
"""
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.api_contract import build_api_contract
from besser.generators.react.react import ReactGenerator
from besser.generators.sql import SQLGenerator

TYPES = {"str": StringType, "int": IntegerType}
KEYS = {"str": ["b-1", "b-2"], "int": [71, 72]}


def _model(parent_id: Property = None, book_id: Property = None, novel: bool = False,
           review_of: str = None, adapted: bool = False) -> DomainModel:
    publication = Class(name="Publication", is_abstract=True, attributes={Property(name="title", type=StringType)})
    book = Class(name="Book", attributes={Property(name="pages", type=IntegerType)})
    publication_map = Class(name="Map", attributes={Property(name="scale", type=IntegerType)})
    if parent_id:
        publication.add_attribute(parent_id)
    if book_id:
        book.add_attribute(book_id)
    types = {publication, book, publication_map}
    generalizations = {Generalization(general=publication, specific=book),
                       Generalization(general=publication, specific=publication_map)}
    associations = set()
    if novel:
        types.add(Class(name="Novel", attributes={Property(name="genre", type=StringType)}))
        generalizations.add(Generalization(general=book, specific=next(c for c in types if c.name == "Novel")))
    if review_of:
        review = Class(name="Review", attributes={Property(name="text", type=StringType)})
        target = next(c for c in types if c.name == review_of)
        types.add(review)
        associations.add(BinaryAssociation(name="about", ends={
            Property(name="subject", type=target, multiplicity=Multiplicity(1, 1)),
            Property(name="reviews", type=review, multiplicity=Multiplicity(0, "*")),
        }))
    if adapted:
        associations.add(BinaryAssociation(name="adapts", ends={
            Property(name="source", type=book, multiplicity=Multiplicity(1, 1)),
            Property(name="adaptations", type=next(c for c in types if c.name == "Novel"),
                     multiplicity=Multiplicity(0, "*")),
        }))
    return DomainModel(name="Catalogue", types=types, associations=associations, generalizations=generalizations)


def _identifier(type_name: str, name: str = "code", is_id: bool = True) -> Property:
    return Property(name=name, type=TYPES[type_name], is_id=is_id)


VARIANTS = {
    f"{where}_{type_name}{suffix}": (where, type_name, options)
    for where in ("parent", "subclass") for type_name in TYPES
    for suffix, options in (("", {}), ("_specialized", {"novel": True}), ("_referenced", {"review_of": "Book"}),
                            ("_specialized_and_referenced", {"novel": True, "review_of": "Novel"}))
}


@pytest.fixture(params=VARIANTS)
def variant(request):
    where, type_name, options = VARIANTS[request.param]
    return _model(**{"parent_id" if where == "parent" else "book_id": _identifier(type_name)}, **options)


def _run_generated_tests(model: DomainModel, folder) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    BackendGenerator(model, output_dir=str(folder), tests=True).generate()
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=folder,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_generated_tests_pass(variant, tmp_path):
    _run_generated_tests(variant, tmp_path)


@pytest.mark.parametrize("type_name", TYPES)
def test_the_generated_tests_pass_with_an_identifier_on_both(type_name, tmp_path):
    model = _model(_identifier(type_name), _identifier(type_name, "isbn"), review_of="Book")
    _run_generated_tests(model, tmp_path)


@pytest.mark.parametrize("type_name", TYPES)
def test_an_attribute_named_id_on_the_parent_is_the_key_of_each_subclass(type_name, tmp_path):
    """It was typed as an integer in every subclass, while the API took the parent's type for it."""
    _run_generated_tests(_model(_identifier(type_name, "id", is_id=False), review_of="Book"), tmp_path)


READS = """
    keys = {keys!r}
    books = [client.post("/book/", json={{"title": f"B{{i}}", "pages": i, "code": key}})
             for i, key in enumerate(keys)]
    again = client.post("/book/", json={{"title": "again", "pages": 1, "code": keys[0]}})
    sheet = client.post("/map/", json={{"title": "M", "scale": 3{map_key}}})
    from sql_alchemy import Base
    publications = client.get("/publication/").json()
    print(json.dumps({{
        "created": [answer.status_code for answer in books + [sheet]],
        "duplicate": again.status_code,
        "by_code": [client.get(f"/book/{{key}}/").json()["book"]["title"] for key in keys],
        "publications": sorted(item["title"] for item in publications),
        "through_parent": client.get(f"/publication/{{publications[0][{parent_key!r}]}}/").status_code,
        "keys": {{table.name: [column.name for column in table.primary_key] for table in Base.metadata.sorted_tables}},
        "book": sorted(client.get(f"/book/{{keys[0]}}/").json()["book"]),
    }}))
"""


@pytest.mark.parametrize("type_name", TYPES)
@pytest.mark.parametrize("where", ["parent", "subclass"])
def test_records_are_addressed_by_the_identifier_and_listed_by_the_parent(where, type_name, run_generated_backend):
    """Map has no identifier of its own: a Book keyed differently from it is dropped from the parent's list."""
    on_parent = where == "parent"
    model = _model(**{"parent_id" if on_parent else "book_id": _identifier(type_name)})
    map_code = {"str": "m-1", "int": 90}[type_name]
    result = run_generated_backend(model, READS.format(
        keys=KEYS[type_name], map_key=f', "code": {map_code!r}' if on_parent else "",
        parent_key="code" if on_parent else "id"))

    assert result["created"] == [200, 200, 200]
    assert result["duplicate"] == 409
    assert result["by_code"] == ["B0", "B1"]
    assert result["publications"] == ["B0", "B1", "M"]
    # Without a key of the parent a book and a map can both be number 1: no route takes that id
    assert result["through_parent"] == (200 if on_parent else 404)
    key = "code" if on_parent else "id"
    assert result["keys"] == {"book": [key], "map": [key]}

    book = next(cls for cls in build_api_contract(model)["entities"] if cls["name"] == "Book")
    assert book["primary_key"] == "code" and book["id_type"] == type_name
    assert sorted(field["name"] for field in book["read"]) == result["book"]


NOVEL_OF_A_BOOK = """
    book = client.post("/book/", json={{"title": "B", "pages": 1, "code": {keys[0]!r}}})
    novel = client.post("/novel/", json={{"title": "N", "pages": 2, "genre": "g", "code": {keys[1]!r},
                                         "source": {source!r}}})
    novels = client.get("/novel/").json()
    print(json.dumps({{
        "created": [book.status_code, novel.status_code],
        "novels": [item["title"] for item in novels],
        "novel": client.get(f"/novel/{{novels[0]['id']}}/").status_code if novels else None,
    }}))
"""


@pytest.mark.parametrize("type_name", TYPES)
def test_a_subclass_linked_to_its_parent_joins_on_the_key_of_the_parents_table(type_name, run_generated_backend):
    """The mapper compared the subclass's ``id`` with the parent's identifier: a Novel was stored and answered 500,
    and no read found it. The generated tests miss the integer case, whose sample codes equal the row ids."""
    model = _model(book_id=_identifier(type_name), novel=True, adapted=True)
    keys = {"str": ["b-1", "n-1"], "int": [71, 1]}[type_name]
    result = run_generated_backend(model, NOVEL_OF_A_BOOK.format(keys=keys, source=keys[0]))

    assert result == {"created": [200, 200], "novels": ["N"], "novel": 200}


def test_the_sql_tables_have_one_key_column(tmp_path):
    SQLGenerator(_model(book_id=_identifier("str")), output_dir=str(tmp_path / "own")).generate()
    SQLGenerator(_model(parent_id=_identifier("str")), output_dir=str(tmp_path / "inherited")).generate()

    own = (tmp_path / "own" / "tables_sqlite.sql").read_text(encoding="utf-8")
    assert own.count("PRIMARY KEY (id)") == 2 and "UNIQUE (code)" in own
    inherited = (tmp_path / "inherited" / "tables_sqlite.sql").read_text(encoding="utf-8")
    assert inherited.count("PRIMARY KEY (code)") == 2 and "id INTEGER" not in inherited


def test_the_frontend_addresses_rows_like_the_api():
    model = _model(book_id=_identifier("str"), novel=True)
    contract = {cls["name"]: cls["primary_key"] for cls in build_api_contract(model)["entities"]}
    row_keys = {cls.name: ReactGenerator._row_key_fields(cls) for cls in model.get_classes()}

    assert contract == {"Publication": "id", "Book": "code", "Map": "id", "Novel": "id"}
    assert row_keys == {name: [key] for name, key in contract.items()}
    # A select of a Novel sends the key too: the inherited identifier is not what the API addresses it by.
    targets = {cls.name: ReactGenerator._target_key(cls, list(cls.all_attributes())) for cls in model.get_classes()}
    assert targets["Book"] == ("code", "str") and targets["Novel"] == ("id", "int")
