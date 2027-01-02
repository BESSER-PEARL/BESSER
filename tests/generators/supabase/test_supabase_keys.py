"""Foreign keys, the sign-up trigger and the policies use the key column each table really has."""

import re

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType,
)
from besser.generators.supabase import SupabaseGenerator


def _class(name, key, *attributes):
    return Class(name, attributes={Property(key, StringType, is_id=True), *attributes})


def _association(name, first, second):
    """``first`` and ``second`` are ``(role, class, lower bound, upper bound)``."""
    return BinaryAssociation(name, {Property(role, cls, multiplicity=Multiplicity(low, high))
                                    for role, cls, low, high in (first, second)})


def _sql(tmp_path, types, associations):
    SupabaseGenerator(DomainModel("Shop", types=set(types), associations=set(associations)),
                      output_dir=str(tmp_path)).generate()
    return next(tmp_path.glob("*.sql")).read_text(encoding="utf-8")


def _table(sql, name):
    """Column name -> its definition, of the ``CREATE TABLE`` of ``name``."""
    body = re.search(rf'CREATE TABLE IF NOT EXISTS public."{name}" \(\n(.*?)\n\);', sql, re.DOTALL).group(1)
    return dict(re.findall(r'^    "(\w+)" (.*?),?$', body, re.MULTILINE))


@pytest.fixture
def custom_keys(tmp_path):
    user, note = _class("User", "userId"), _class("Note", "noteNumber")
    author, book, shelf = _class("Author", "authorId"), _class("Book", "isbn"), Class("Shelf")
    return _sql(tmp_path, [user, note, author, book, shelf], [
        _association("Writes", ("user", user, 1, 1), ("notes", note, 0, "*")),
        _association("Authored", ("author", author, 1, 1), ("books", book, 0, "*")),
        _association("Stands", ("shelves", shelf, 0, "*"), ("items", book, 0, "*")),
        _association("Cites", ("source", book, 0, 1), ("remarks", note, 0, "*")),
    ])


def test_every_foreign_key_names_the_key_of_its_table(custom_keys):
    """Every reference said ``(id)``, also to a table whose key is ``isbn``: the migration stopped with
    'column "id" referenced in foreign key constraint does not exist'."""
    references = re.findall(r'REFERENCES public\."(\w+)"\("?(\w+)"?\)', custom_keys)
    assert {table for table, _ in references} == {"user", "author", "book", "shelf"}
    for table, column in references:
        assert _table(custom_keys, table).get(column, "").startswith("UUID PRIMARY KEY"), (table, column)
    assert _table(custom_keys, "book")["isbn"] == "UUID PRIMARY KEY DEFAULT gen_random_uuid()"
    assert _table(custom_keys, "shelf")["id"] == "UUID PRIMARY KEY DEFAULT gen_random_uuid()"


def test_the_trigger_and_the_policies_use_the_key_of_the_user_table(custom_keys):
    """They used ``id`` whatever the key of the user class is called."""
    assert 'INSERT INTO public."user" ("userId")' in custom_keys
    assert 'ON CONFLICT ("userId") DO NOTHING' in custom_keys
    policies = re.findall(r'CREATE POLICY "user_\w+" ON public\."user"\n(.*?);', custom_keys, re.DOTALL)
    assert len(policies) == 4
    assert all('((SELECT auth.uid()) = "userId")' in policy for policy in policies)


def test_the_user_table_accepts_a_row_with_only_its_key(tmp_path):
    """The sign-up trigger inserts only the key, so a required ``name`` or a mandatory company on ``User``
    refused every registration with "null value in column ... violates not-null constraint"."""
    user = _class("User", "id", Property("name", StringType), Property("nick", StringType, is_optional=True))
    company, note = _class("Company", "id", Property("title", StringType)), _class("Note", "id")
    sql = _sql(tmp_path, [user, company, note], [
        _association("Employs", ("company", company, 1, 1), ("staff", user, 0, "*")),
        _association("Files", ("folder", company, 1, 1), ("notes", note, 0, "*"))])
    assert _table(sql, "user") == {
        "id": "UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE", "name": "TEXT", "nick": "TEXT"}
    added = dict(re.findall(r'ALTER TABLE public\."(\w+)"\n    ADD COLUMN IF NOT EXISTS "\w+" UUID( NOT NULL)?', sql))
    assert added == {"user": "", "note": " NOT NULL"}
    assert _table(sql, "company")["title"] == "TEXT NOT NULL"
