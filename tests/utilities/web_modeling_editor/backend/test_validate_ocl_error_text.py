"""/validate-diagram tells the user what is wrong with a constraint, and nothing about the server.

An OCL error (bad syntax, an unknown property) is the feature and reaches the response. A failure of
the check itself is a bug: its text (an internal path, a Python message) goes to the log, and the
response carries one fixed sentence.
"""

import logging
import os
import sys

import pytest

from besser.utilities.web_modeling_editor.backend.services.validators import ocl_checker
from besser.utilities.web_modeling_editor.backend.services.validators.ocl_checker import (
    OCL_CHECK_FAILED_MESSAGE,
    check_ocl_constraint,
)
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram

INTERNAL_PATH = os.path.join(sys.prefix, "lib", "internal.cfg")
# What must never reach a response: a traceback, a source location, a server path.
SERVER_DETAILS = ("Traceback", 'File "', INTERNAL_PATH, sys.prefix, os.getcwd())


def _class_diagram(constraint):
    return {"title": "Books", "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": [
        {"id": "c1", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
         "data": {"name": "Book", "methods": [], "attributes": [
             {"id": "a1", "name": "title", "attributeType": "str", "visibility": "public"}]}},
        {"id": "k1", "type": "ClassOCLConstraint", "position": {"x": 0, "y": 200}, "width": 200, "height": 80,
         "data": {"name": "", "expression": constraint}},
    ], "edges": []}}


@pytest.fixture
def broken_check(monkeypatch):
    """The check itself fails, with an error whose text names a server file."""
    def fail(_model):
        raise FileNotFoundError(2, "No such file or directory", INTERNAL_PATH)
    monkeypatch.setattr(ocl_checker, "_collect_all_constraints", fail)


def test_a_failing_check_returns_a_fixed_message_and_logs_the_error(broken_check, caplog):
    model = process_class_diagram(_class_diagram("context Book inv a: self.title <> 'x'"))

    with caplog.at_level(logging.ERROR, logger=ocl_checker.logger.name):
        result = check_ocl_constraint(model)

    assert result["success"] is False
    assert result["message"] == OCL_CHECK_FAILED_MESSAGE
    assert [record.exc_info[0] for record in caplog.records] == [FileNotFoundError]


def test_a_failing_check_reaches_the_response_as_the_fixed_message(client, broken_check):
    response = client.post("/besser_api/validate-diagram", json=_class_diagram("context Book inv a: self.title <> 'x'"))

    assert response.status_code == 200
    assert response.json()["ocl_message"] == OCL_CHECK_FAILED_MESSAGE
    assert not [detail for detail in SERVER_DETAILS if detail in response.text]


@pytest.mark.parametrize("constraint, explanation", [
    ("context Book inv b: self.titel <> 'x'", "Property 'titel' not found in context 'Book'"),
    ("context Book inv c: self.title <> ", "the operand on the right is missing"),
])
def test_an_ocl_error_still_tells_the_user_what_is_wrong(client, constraint, explanation):
    response = client.post("/besser_api/validate-diagram", json=_class_diagram(constraint))

    assert response.status_code == 200
    assert [w for w in response.json()["warnings"] if explanation in w]
    assert not [detail for detail in SERVER_DETAILS if detail in response.text]
