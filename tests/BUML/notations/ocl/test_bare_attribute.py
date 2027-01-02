"""``context Book inv: active`` is ``self.active``: OCL lets a rule leave ``self`` out.

``parse_ocl`` raised a ``TypeError`` for it, so the editor answered "An unexpected error occurred"
for the whole diagram.
"""

import pytest

from besser.BUML.metamodel.structural import BooleanType, Class, DomainModel, Property
from besser.BUML.notations.ocl import BOCLSyntaxError, parse_ocl
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.ocl_parser import (
    process_ocl_constraints,
)


@pytest.fixture
def model():
    return DomainModel("Library", types={Class("Book", attributes={Property("active", BooleanType)})})


@pytest.mark.parametrize("body", ["active", "(active)"])
def test_a_bare_attribute_is_read_as_self(model, body):
    assert parse_ocl(f"context Book inv: {body}", model).expression == "self.active"


def test_null_alone_is_a_syntax_error(model):
    with pytest.raises(BOCLSyntaxError, match="needs a condition"):
        parse_ocl("context Book inv: null", model)


def test_the_editor_keeps_the_bare_attribute_and_reports_null(model):
    rules, warnings = process_ocl_constraints("context Book inv a: active inv b: null", model, 1)

    assert [constraint.expression for _, constraint, _, _ in rules] == ["context Book inv a: active"]
    [warning] = warnings
    assert "needs a condition" in warning
