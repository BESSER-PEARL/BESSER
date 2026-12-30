"""SQL scripts read as class diagrams: whole schemas as databases dump them, then one rule at a time.

Each ``schemas/<name>.sql`` has its expected diagram, and what is reported as left out, in ``schemas/<name>.txt``.
"""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("sqlglot")

from besser.BUML.metamodel.structural import (  # noqa: E402
    AnyType, AssociationClass, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral,
    FloatType, IntegerType, Multiplicity, Property, StringType, TimeDeltaType, TimeType,
)
from besser.BUML.notations.ocl import parse_ocl  # noqa: E402
from besser.BUML.notations.sql import SQLImportError, read_sql  # noqa: E402
from besser.BUML.notations.sql.script import MAX_TABLES, read_script  # noqa: E402
from besser.generators.backend import BackendGenerator  # noqa: E402
from besser.generators.sql import SQLGenerator  # noqa: E402
from tests.BUML.notations.sql.outline import outline  # noqa: E402
from tests.generators.backend.generated_app import booted  # noqa: E402

SCHEMAS = sorted((Path(__file__).parent / "schemas").glob("*.sql"))
DIALECTS = {"shop_postgres_dump": "postgres", "blog_mysql_dump": "mysql", "music_sqlite": "sqlite",
            "company_sqlserver": "tsql"}


def _name(path: Path) -> str:
    return path.stem


@pytest.mark.parametrize("schema", SCHEMAS, ids=_name)
def test_a_schema_becomes_its_class_diagram(schema):
    model, left_out = read_sql(schema.read_text(encoding="utf-8"), schema.stem)
    assert outline(model) + "".join(f"left out {message}\n" for message in left_out) \
        == schema.with_suffix(".txt").read_text(encoding="utf-8")
    assert model.validate(raise_exception=False)["errors"] == []


@pytest.mark.parametrize("name", DIALECTS)
def test_the_dialect_is_found_from_the_script(name):
    script = next(schema for schema in SCHEMAS if schema.stem == name).read_text(encoding="utf-8")
    assert read_script(script).dialect == DIALECTS[name]


@pytest.mark.parametrize("schema", SCHEMAS, ids=_name)
def test_the_generated_backend_starts_and_stores_a_record_of_each_class(schema, tmp_path):
    model, _ = read_sql(schema.read_text(encoding="utf-8"), schema.stem)
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    tests = ["tests"]
    if schema.stem == "people_postgres":
        # One by one: the generated fixture cannot drop tables that refer to each other in a ring once they hold rows.
        tests = [f"tests/test_generated_api.py::test_{cls.name.lower()}" for cls in model.get_classes()]
    for test in tests:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test], cwd=tmp_path,
                                capture_output=True, text=True, timeout=300, check=False)
        assert result.returncode == 0, result.stdout[-3000:]
        assert " passed" in result.stdout


# Not sales_schemas: its key customer_no is an integer, and the tables BESSER generates let the database number it.
@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mssql", "oracle"])
@pytest.mark.parametrize("schema", [path for path in SCHEMAS if path.stem != "sales_schemas"], ids=_name)
def test_the_sql_besser_generates_is_read_back(schema, dialect, tmp_path):
    def shape(model):  # the names of the generated tables are in lower case
        return sorted((cls.name.lower(), type(cls).__name__,
                       sorted((attribute.name.lower(), attribute.is_optional) for attribute in cls.attributes))
                      for cls in model.get_classes())

    model, _ = read_sql(schema.read_text(encoding="utf-8"), schema.stem)
    SQLGenerator(model, output_dir=str(tmp_path), sql_dialect=dialect).generate()
    again, left_out = read_sql((tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8"))
    assert shape(again) == shape(model)
    assert len(again.associations) == len(model.associations)
    assert len(again.generalizations) == len(model.generalizations)
    assert not any("Not understood" in message for message in left_out)


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mariadb", "mssql", "oracle"])
def test_an_attribute_with_several_values_is_read_back(dialect, tmp_path):
    """The column is a text with a JSON list, and was read as an attribute with one text."""
    genre = Enumeration("Genre", {EnumerationLiteral("FICTION"), EnumerationLiteral("POEM")})
    types = [AnyType, BooleanType, DateTimeType, DateType, FloatType, IntegerType, StringType, TimeDeltaType, TimeType, genre]
    book = Class("Book", {Property("order", StringType, multiplicity=Multiplicity(1, "*")), Property("title", StringType)}
                 | {Property(f"{type_.name.lower()}s", type_, multiplicity=Multiplicity(0, "*")) for type_ in types})
    SQLGenerator(DomainModel("Library", {book, genre}), output_dir=str(tmp_path), sql_dialect=dialect).generate()

    model, left_out = read_sql((tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8"))

    def shape(cls):
        return {(attribute.name, attribute.type.name, attribute.multiplicity.min, attribute.multiplicity.max)
                for attribute in cls.attributes}

    assert shape(model.get_class_by_name("Book")) == shape(book) and left_out == []
    (read,) = model.get_enumerations()
    assert {literal.name for literal in read.literals} == {"FICTION", "POEM"}


def _lines(sql: str) -> list[str]:
    return outline(read_sql(sql)[0]).splitlines()


def test_a_join_table_with_columns_is_an_association_class_of_its_two_tables():
    model, left_out = read_sql("""
        CREATE TABLE person (id int PRIMARY KEY, name text);
        CREATE TABLE knows (a_id int NOT NULL REFERENCES person, b_id int NOT NULL REFERENCES person, since date,
                            PRIMARY KEY (a_id, b_id));""")
    knows = model.get_class_by_name("Knows")
    assert isinstance(knows, AssociationClass)
    assert {end.name for end in knows.association.ends} == {"as", "bs"}
    assert left_out == []


@pytest.mark.parametrize("other_use", [
    "c_id int REFERENCES c, PRIMARY KEY (a_id, b_id)",  # a third table
    "PRIMARY KEY (a_id, b_id)); CREATE TABLE note (id int PRIMARY KEY, a_id int, b_id int,"
    " FOREIGN KEY (a_id, b_id) REFERENCES ab (a_id, b_id)",  # rows of it are linked themselves
    "id int PRIMARY KEY",  # the same two objects may be linked twice
])
def test_a_table_that_is_more_than_a_pair_stays_a_class(other_use):
    lines = _lines(f"""
        CREATE TABLE a (id int PRIMARY KEY); CREATE TABLE b (id int PRIMARY KEY); CREATE TABLE c (id int PRIMARY KEY);
        CREATE TABLE ab (a_id int NOT NULL REFERENCES a, b_id int NOT NULL REFERENCES b, {other_use});""")
    assert "class Ab" in lines
    assert "link Ab_a: A.a 1..1 -- Ab.abs 0..*" in lines


def test_a_table_can_reference_itself_and_tables_can_reference_each_other():
    lines = _lines("""
        CREATE TABLE team (id int PRIMARY KEY, lead_id int);
        CREATE TABLE member (id int PRIMARY KEY, team_id int NOT NULL REFERENCES team, mentor_id int REFERENCES member);
        ALTER TABLE team ADD CONSTRAINT lead FOREIGN KEY (lead_id) REFERENCES member (id);""")
    assert [line for line in lines if line.startswith("link")] == [
        "link Member_mentor: Member.mentor 0..1 -- Member.mentor_members 0..*",
        "link Member_team: Team.team 1..1 -- Member.members 0..*",
        "link Team_lead: Member.lead 0..1 -- Team.teams 0..*"]


def test_defaults_become_values_of_the_type_or_are_named():
    model, left_out = read_sql("""CREATE TABLE a (
        i int DEFAULT '5', f float DEFAULT 1, n int DEFAULT -3, b boolean DEFAULT false, d date DEFAULT '2024-01-31',
        e text DEFAULT '', z text DEFAULT NULL, wrong int DEFAULT 'x', computed text DEFAULT upper('x'));""")
    values = {attribute.name: attribute.default_value for attribute in model.get_class_by_name("A").attributes}
    assert values == {"i": 5, "f": 1.0, "n": -3, "b": False, "d": "2024-01-31", "e": "", "z": None, "wrong": None,
                      "computed": None}
    assert left_out == ["Defaults and values the database computes were left out: a.wrong, a.computed"]


@pytest.mark.parametrize("column, type_, first, second", [
    ("date", "DATE", "2026-01-01", "2026-12-25"), ("size", "INT", 1, 2), ("first", "TEXT", "a", "b"),
    ("set", "TEXT", "a", "b"), ("name", "TEXT", "a", "b")])
def test_a_unique_column_named_like_a_word_of_ocl_is_unique_in_the_backend(column, type_, first, second, tmp_path):
    """``isUnique(size)`` is no OCL: the rule was lost, and the backend stored the second equal value."""
    model, left_out = read_sql(f"CREATE TABLE holiday (id SERIAL PRIMARY KEY, {column} {type_} UNIQUE);")
    (rule,) = model.constraints
    assert [attribute.name for attribute in parse_ocl(rule.expression, model).ast.arguments] == [column]
    assert left_out == []

    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        answers = [client.post("/holiday/", json={column: value}).status_code for value in (first, first, second)]
    assert answers == [200, 409, 200]


@pytest.mark.parametrize("table, column", [("date", "email"), ("bag", "size"), ("holiday", '"self"'),
                                           ("holiday", '"null"'), ("holiday", "größe")])
def test_a_unique_column_ocl_cannot_name_is_left_out_and_named(table, column):
    model, left_out = read_sql(f"CREATE TABLE {table} (id SERIAL PRIMARY KEY, {column} TEXT UNIQUE);")
    assert model.constraints == set()
    shown = column.strip('"')
    assert left_out == ["Rules that one column is unique were left out, OCL cannot read the name of the column or its "
                        f"table: {table}.{shown}"]


PERSON = "CREATE TABLE person (id SERIAL PRIMARY KEY, status text, name text NOT NULL);"


@pytest.mark.parametrize("child, lost", [
    ("(id int PRIMARY KEY REFERENCES person (id), status varchar(20) NOT NULL DEFAULT 'hired')", ["employee.status"]),
    # Two columns of the database, also when they are declared alike; INHERITS makes one of them.
    ("(id int PRIMARY KEY REFERENCES person (id), status text)", ["employee.status"]),
    ("(status text, pay int) INHERITS (person)", []),
    ("(status text DEFAULT 'hired') INHERITS (person)", ["employee.status"])])
def test_a_column_the_extended_table_has_too_is_named(child, lost):
    """The model has a name once in a hierarchy, so the column of the subclass is not in it."""
    model, left_out = read_sql(f"{PERSON} CREATE TABLE employee {child};")
    assert "status" not in {attribute.name for attribute in model.get_class_by_name("Employee").attributes}
    assert left_out == [f"Columns were left out, the table they extend has one of the same name: {column}"
                        for column in lost]


@pytest.mark.parametrize("script, message", [
    ("CREATE TABLE u (id SERIAL PRIMARY KEY, email text); CREATE UNIQUE INDEX i ON u (lower(email));",
     "Conditions the model has no place for were left out: u (unique LOWER(email))"),
    ("CREATE TABLE u (id SERIAL PRIMARY KEY, email text); CREATE UNIQUE INDEX i ON u (email) NULLS NOT DISTINCT;",
     "Not understood: line 1 (CREATE UNIQUE INDEX i ON u (email) NULLS NOT DISTINCT)"),
    ("CREATE TABLE `u` (`id` int NOT NULL AUTO_INCREMENT PRIMARY KEY, `n` varchar(300), UNIQUE KEY `k` (`n`(191))) "
     "ENGINE=InnoDB;", "Conditions the model has no place for were left out: u (unique `n`(191))"),
])
def test_a_unique_index_the_model_cannot_hold_is_named(script, message):
    model, left_out = read_sql(script)
    assert model.constraints == set() and left_out == [message]


def test_the_unique_indexes_of_sql_server_are_rules():
    model, _ = read_sql("""CREATE TABLE [u] ([id] [int] IDENTITY(1,1) PRIMARY KEY, [a] [int] NOT NULL, [b] [int] NOT NULL)
GO
CREATE UNIQUE NONCLUSTERED INDEX [i] ON [u] ([a] ASC)
GO
CREATE UNIQUE NONCLUSTERED INDEX [j] ON [u] ([b] ASC)
GO""")
    assert {rule.name for rule in model.constraints} == {"U_a_unique", "U_b_unique"}


MOOD = "CREATE TYPE mood AS ENUM ('ok', 'glad'); CREATE TABLE p (id SERIAL PRIMARY KEY, m mood NOT NULL);"


@pytest.mark.parametrize("change, literals", [
    ("ADD VALUE 'sad'", "ok, glad, sad"), ("ADD VALUE IF NOT EXISTS 'sad' BEFORE 'glad'", "ok, sad, glad"),
    ("ADD VALUE 'view' AFTER 'ok'", "ok, view, glad"), ("ADD VALUE IF NOT EXISTS 'ok'", "ok, glad"),
    ("OWNER TO ann", "ok, glad")])
def test_a_value_added_to_an_enumeration_later_is_a_literal(change, literals):
    model, left_out = read_sql(f"{MOOD} ALTER TYPE public.mood {change};")
    assert f"enum Mood: {literals}" in outline(model).splitlines()
    assert left_out == []


@pytest.mark.parametrize("change", ["RENAME VALUE 'ok' TO 'fine'", "RENAME TO feeling"])
def test_another_change_of_an_enumeration_is_named(change):
    assert read_sql(f"{MOOD} ALTER TYPE mood {change};")[1] == [f"Not understood: line 1 (ALTER TYPE mood {change})"]


def test_checks_become_enumerations_and_ranges_or_are_named():
    model, left_out = read_sql("""CREATE TABLE a (
        s text CHECK (s = 'a' OR s = 'b'), p numeric(4,2) CHECK (p BETWEEN 0 AND 99.99), q int CHECK (0 < q),
        k int CHECK (k IN (1, 2, 3)), t text CHECK (length(t) > 3));""")
    assert outline(model).splitlines() == [
        "class A", "  s: AS?", "  p: float? precision=4 scale=2 min_value=0.0 max_value=99.99", "  q: int? min_value=1", "  k: int?",
        "  t: str?", "enum AS: a, b"]
    assert left_out == [
        "Conditions the model has no place for were left out: a (k IN (1, 2, 3)), a (LENGTH(t) > 3)"]


def test_names_no_model_can_have_are_changed_and_named():
    model, left_out = read_sql('CREATE TABLE "2nd table" ("a-b" int, "a b" int, "select" int);'
                               'CREATE TABLE x.t (a int); CREATE TABLE y.t (a int);')
    assert {cls.name for cls in model.get_classes()} == {"_2ndTable", "T", "YT"}
    assert left_out == ["Names were changed, a model has letters, digits and _ only: "
                        "2nd table.a-b (a_b), 2nd table.a b (a_b2)"]


def test_only_the_words_that_cannot_be_read_are_lost():
    """The first is how Oracle writes a table out; the column and the key were lost with the last word."""
    model, left_out = read_sql(
        'CREATE TABLE a (code NUMBER(6,0) CONSTRAINT nn NOT NULL ENABLE, y int ??? , CONSTRAINT pk PRIMARY KEY (code) '
        "USING INDEX PCTFREE 10 ENABLE);\nCREATE TABLE b (n text, y int (;")
    assert outline(model).splitlines() == ["class A", "  code: int is_id", "  y: int?", "class B", "  n: str?"]
    assert left_out == ["Not understood: line 1 (ENABLE), line 1 (???), line 1 (PCTFREE 10 ENABLE), "
                        "line 2 (y int ()"]


def test_what_is_in_a_routine_or_in_data_is_no_table():
    model, _ = read_sql("CREATE TABLE a (n text);\nCOPY a (n) FROM stdin;\nCREATE TABLE b (n text);\n\\.\n"
                        "INSERT INTO a VALUES ('CREATE TABLE c (n text);');\n-- CREATE TABLE d (n text);\n"
                        "DELIMITER //\nCREATE PROCEDURE p() BEGIN CREATE TABLE e (n text); END//\nDELIMITER ;\n")
    assert [cls.name for cls in model.get_classes()] == ["A"]


@pytest.mark.parametrize("text", ["", "hello", "SELECT 1;", "CREATE TABLE", "CREATE TABLE a ('", '{"a": [1]}'])
def test_a_text_without_a_table_is_refused_with_the_reason(text):
    with pytest.raises(SQLImportError, match="No table was found|cannot be read as SQL"):
        read_sql(text)


def test_a_script_with_too_many_tables_is_refused():
    with pytest.raises(SQLImportError, match=str(MAX_TABLES)):
        read_sql("".join(f"CREATE TABLE t{number} (n int);" for number in range(MAX_TABLES + 1)))


def test_quoted_names_do_not_make_a_script_mysql():
    """To MySQL a text in double quotes is a value: the column was lost, and so was its enumeration."""
    script = """
        CREATE TYPE "Role" AS ENUM ('USER', 'ADMIN');
        CREATE TABLE "User" ("id" SERIAL PRIMARY KEY, "role" "Role" NOT NULL DEFAULT 'USER');
        CREATE TABLE "Tag" ("id" SERIAL PRIMARY KEY, "name" TEXT NOT NULL);
        CREATE TABLE "_TagToUser" ("A" INT NOT NULL REFERENCES "Tag"("id"), "B" INT NOT NULL REFERENCES "User"("id"));
        CREATE UNIQUE INDEX "_TagToUser_AB" ON "_TagToUser"("A", "B");"""
    assert _lines(script) == [
        "class Tag", "  name: str", "class User", "  role: Role default_value='USER'", "enum Role: USER, ADMIN",
        "link _TagToUser: Tag.tags 0..* -- User.users 0..*"]


def test_a_script_of_sql_server_is_not_read_as_sqlite():
    """No dialect reads this ending of a table whole, so both were as good, and SQLite does not know the types."""
    script = """CREATE TABLE [dbo].[P] ([Id] [int] NOT NULL, [Price] [money] NOT NULL, [S] [smallmoney], PRIMARY KEY ([Id])
    ) ON [PRIMARY] TEXTIMAGE_ON [PRIMARY]
    GO"""
    assert read_script(script).dialect == "tsql"
    model, left_out = read_sql(script, "shop")
    assert {attribute.name: attribute.type.name for attribute in model.get_class_by_name("P").attributes} == {
        "Price": "float", "S": "float"}
    assert left_out == []


TEAMS = """CREATE TABLE old (id int PRIMARY KEY);
CREATE TABLE team (id int PRIMARY KEY, name text NOT NULL, junk text, kind text CHECK (kind IN ('a', 'b')));
CREATE TABLE player (id int PRIMARY KEY, team_ref int NOT NULL REFERENCES team (id), age int);
"""


def test_what_a_script_drops_or_renames_later_is_dropped_or_renamed():
    model, left_out = read_sql(TEAMS + """DROP TABLE IF EXISTS old, never_there;
    ALTER TABLE team DROP COLUMN junk;
    ALTER TABLE team RENAME COLUMN kind TO sort;
    ALTER TABLE player RENAME COLUMN team_ref TO club_id;
    ALTER TABLE team RENAME TO club;
    ALTER TABLE player ALTER COLUMN age TYPE text;""", "teams")
    assert outline(model).splitlines() == [
        "class Club", "  name: str", "  sort: ClubSort?", "class Player", "  age: str?", "enum ClubSort: a, b",
        "link Player_club: Club.club 1..1 -- Player.players 0..*"]
    assert left_out == ["Tables the script drops again were left out: old"]


def test_a_column_mysql_changes_has_its_last_name_and_type():
    model, _ = read_sql("CREATE TABLE `a` (`id` int NOT NULL, `b` varchar(3), PRIMARY KEY (`id`)) ENGINE=InnoDB;"
                        "ALTER TABLE a CHANGE b title varchar(80) NOT NULL;", "a")
    (title,) = model.get_class_by_name("A").attributes
    assert (title.name, title.max_length, title.is_optional) == ("title", 80, False)


@pytest.mark.parametrize("statement, message", [
    ("ALTER TABLE team DROP CONSTRAINT k;", "Changes of a table were not applied: team (DROP CONSTRAINT k)"),
    ("RENAME TABLE team TO club;", "Not understood: line 4 (RENAME TABLE team TO club)"),
    ("CREATE UNIQUE INDEX u ON team (name) WHERE junk IS NULL;",
     "Conditions the model has no place for were left out: team (unique name, for some rows)"),
    ("DELIMITER //\nCREATE TRIGGER t BEFORE INSERT ON team FOR EACH ROW BEGIN SET x = 1; END//\nDELIMITER ;",
     "The database's functions, procedures and triggers were left out: line 5"),
])
def test_a_later_statement_that_is_not_applied_is_named(statement, message):
    assert message in read_sql(TEAMS + statement, "teams")[1]


UP = "CREATE TABLE users (id int PRIMARY KEY);\nCREATE TABLE posts (id int PRIMARY KEY, author int REFERENCES users);\n"


@pytest.mark.parametrize("up, down", [("-- +goose Up", "-- +goose Down"), ("-- migrate:up", "-- migrate:down"),
                                      ("-- +migrate Up", "-- +migrate Down")])
@pytest.mark.parametrize("undo", ["DROP TABLE posts; DROP TABLE users;", "DROP TABLE posts;",
                                  "ALTER TABLE posts DROP COLUMN author;"])
def test_the_part_of_a_migration_that_undoes_it_is_not_read(up, down, undo):
    model, left_out = read_sql(f"{up}\n{UP}{down}\n{undo}\n", "blog")
    assert sorted(cls.name for cls in model.get_classes()) == ["Posts", "Users"]
    assert len(model.associations) == 1
    assert left_out == []


def test_a_later_migration_after_a_down_part_is_read():
    model, _ = read_sql(f"-- +goose Up\n{UP}-- +goose Down\nDROP TABLE users;\n"
                        "-- +goose Up\nCREATE TABLE tags (id int PRIMARY KEY);\n-- +goose Down\nDROP TABLE tags;", "b")
    assert sorted(cls.name for cls in model.get_classes()) == ["Posts", "Tags", "Users"]


def test_a_script_that_drops_every_table_keeps_them_and_says_so():
    model, left_out = read_sql(UP + "DROP TABLE posts;\nDROP TABLE users;", "blog")
    assert sorted(cls.name for cls in model.get_classes()) == ["Posts", "Users"]
    assert left_out == ["The script drops every table it creates, so they were kept: posts, users"]


@pytest.mark.parametrize("statement", [
    ";\nEXEC sp_rename 'team.name', 'title', 'COLUMN';",
    "\nGO\nEXEC sys.sp_rename 'team.name', 'title', 'COLUMN'\nGO",
    "\nEXEC sp_rename 'team.name', 'title', 'COLUMN'",
    ";\nsp_rename 'team.name', 'title', 'COLUMN';",
])
@pytest.mark.parametrize("head", ["CREATE TABLE team (id int PRIMARY KEY, name text)",
                                  "CREATE TABLE [dbo].[team] ([id] int IDENTITY(1,1) PRIMARY KEY, [name] nvarchar(9))"])
def test_sp_rename_is_named(head, statement):
    _, left_out = read_sql(head + statement, "teams")
    assert any(message.startswith("Not understood") and "sp_rename 'team.name'" in message for message in left_out)


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mariadb", "mssql", "oracle"])
def test_the_digits_of_a_script_besser_wrote_come_back(tmp_path, dialect):
    """The precision and scale were dropped without a word."""
    book = Class("Book", attributes={Property("price", FloatType, precision=10, scale=2, default_value=1.5),
                                     Property("rate", FloatType, precision=5, scale=5), Property("plain", FloatType)})
    SQLGenerator(DomainModel("Shop", types={book}), str(tmp_path), sql_dialect=dialect).generate()

    model, left_out = read_sql((tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8"))

    [cls] = model.get_classes()
    assert {a.name: (a.type.name, a.precision, a.scale, a.default_value) for a in cls.attributes} == {
        "price": ("float", 10, 2, 1.5), "rate": ("float", 5, 5, None), "plain": ("float", None, None, None)}
    assert left_out == []


def test_a_default_with_more_digits_than_its_column_is_named():
    model, left_out = read_sql("CREATE TABLE a (n numeric(4,2) DEFAULT 1.005, m numeric(4,2) DEFAULT 100, k numeric(4,2) DEFAULT 1.5)")
    assert outline(model).splitlines() == [
        "class A", "  n: float? precision=4 scale=2", "  m: float? precision=4 scale=2",
        "  k: float? precision=4 scale=2 default_value=1.5"]
    assert left_out == ["Defaults with more digits than their column were left out: a.n (1.005), a.m (100.0)"]


def test_digits_that_a_model_cannot_have_are_named():
    model, left_out = read_sql("CREATE TABLE a (n numeric(3,5), whole numeric(8), real_ double precision, f float(24))")
    assert outline(model).splitlines() == [
        "class A", "  n: float?", "  whole: int?", "  real_: float?", "  f: float?"]
    assert left_out == ["Precisions and scales were left out, a model has from 0 digits after the point up to the "
                        "precision: a.n (3, 5)"]
