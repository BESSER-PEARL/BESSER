"""A repository's ``.sql`` file is read as its data model ("Continue from GitHub" on a repo without a BESSER model)."""

from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.repo_sql import read_repo_sql

SCHEMA = "CREATE TABLE customer (id INT PRIMARY KEY, email VARCHAR(80) NOT NULL UNIQUE);\n"


def _write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_the_schema_file_is_read_with_its_deviations_and_trace(tmp_path):
    _write(tmp_path, "db/schema.sql", SCHEMA)
    result = read_repo_sql(str(tmp_path))
    assert result is not None
    assert [cls.name for cls in result.model.get_classes()] == ["customer"]
    assert result.name == "db/schema.sql" and result.dialect == "mysql" and result.others == []
    assert result.trace and isinstance(result.warnings, list)


def test_other_schema_files_are_named_not_silently_dropped(tmp_path):
    _write(tmp_path, "schema.sql", SCHEMA)
    _write(tmp_path, "old/other.sql", "CREATE TABLE a (id INT PRIMARY KEY);")
    result = read_repo_sql(str(tmp_path))
    assert result.name == "schema.sql" and result.others == ["old/other.sql"]


def test_a_repo_without_a_table_in_its_sql_has_no_schema(tmp_path):
    _write(tmp_path, "seed.sql", "INSERT INTO t VALUES (1);")
    _write(tmp_path, "node_modules/x/schema.sql", SCHEMA)
    assert read_repo_sql(str(tmp_path)) is None


def test_a_postgresql_dump_is_read_as_postgresql(tmp_path):
    _write(tmp_path, "schema.sql", "CREATE TABLE a (id SERIAL PRIMARY KEY);")
    assert read_repo_sql(str(tmp_path)).dialect == "postgresql"
