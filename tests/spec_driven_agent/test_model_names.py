"""Identifier validation for model element names an LLM wrote (S38, security prerequisite P5).

``NamedElement.name`` accepts ``/``, ``.``, quotes and parentheses, and the generators turn model
names into file paths and code (``routers/<class>.py``). Every name an LLM authors for the model
must be refused before generation unless it is an identifier in both Python and TypeScript.
"""

from __future__ import annotations

import pytest

from besser.spec_driven_agent.pipeline.model_names import MAX_MODEL_NAME_LENGTH, model_name_refusal


@pytest.mark.parametrize("name", ["Book", "dueDate", "due_date", "_internal", "ISBN13", "Package", "x" * 63])
def test_an_identifier_is_accepted(name):
    assert model_name_refusal(name) is None


@pytest.mark.parametrize("name, reason", [
    (None, "not a string"),
    (3, "not a string"),
    ("", "not an ASCII identifier"),
    ("../etc", "not an ASCII identifier"),
    ("routers/book", "not an ASCII identifier"),
    ("due.date", "not an ASCII identifier"),
    ("O'Brien", "not an ASCII identifier"),
    ('say"hi"', "not an ASCII identifier"),
    ("len()", "not an ASCII identifier"),
    ("has space", "not an ASCII identifier"),
    ("bad-hyphen", "not an ASCII identifier"),
    ("1st", "not an ASCII identifier"),
    ("price$", "not an ASCII identifier"),   # a TypeScript identifier, not a Python one
    ("Café", "not an ASCII identifier"),     # B-OCL identifiers are ASCII only
    ("class", "a Python keyword"),
    ("None", "a Python keyword"),
    ("delete", "a TypeScript reserved word"),
    ("interface", "a TypeScript reserved word"),
    # A SQLAlchemy column named __tablename__ replaces the table name; __secret is mangled to _Book__secret.
    ("__tablename__", "starts with __, a Python system or private name"),
    ("__secret", "starts with __, a Python system or private name"),
    ("x" * 64, f"longer than {MAX_MODEL_NAME_LENGTH} characters"),
])
def test_a_name_that_is_no_identifier_in_python_and_typescript_is_refused(name, reason):
    assert model_name_refusal(name) == reason
