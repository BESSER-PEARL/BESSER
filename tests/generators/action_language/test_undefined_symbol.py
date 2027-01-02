"""A method body with a mistake must be reported with the method's name, not crash.

Students on student.besser-pearl.org (2026-12-08, run 5e6551eb) wrote a loop over an
association end without ``this.``; the type checker raised AttributeError while building
its "Undefined symbol" message, and the editor showed a bare HTTP 500.
"""
import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
from besser.BUML.notations.action_language.ActionLanguageASTBuilder import parse_bal
from besser.generators.action_language.RESTGenerator import bal_to_rest


def _library():
    library = Class(name="Library")
    library.attributes = {Property(name="name", type=StringType), Property(name="size", type=IntegerType)}
    return DomainModel(name="M", types={library}), library


def _check(body: str) -> str:
    model, library = _library()
    function = parse_bal(model, library, "def count_long() -> int {\n" + body + "\n}")
    with pytest.raises(ValueError) as exc:
        bal_to_rest(function, library.name)
    assert "Library.count_long" in str(exc.value)
    return str(exc.value)


@pytest.mark.parametrize("body", [
    "c = 0; for(book in books.reverse()){ c = c + 1; } return c;",  # the students' shape
    "c = 0; for(book in books){ c = c + 1; } return c;",
    "return books;",
    "y = books + 1; return y;",
    "this.size = books; return 0;",
])
def test_undefined_symbol_is_reported(body):
    assert 'Undefined symbol "books"' in _check(body)


@pytest.mark.parametrize("body", ["return missing();", "return missing(1) + 2;", "return c();"])
def test_a_call_of_something_else_than_a_function_is_reported(body):
    """It was an AttributeError without the method's name."""
    assert "is not a function" in _check("c = 0; " + body)


@pytest.mark.parametrize("operator", [">", "<", ">="])
def test_comparison_type_error_is_reported(operator):
    message = _check(f'if (this.name {operator} 1) {{ return 1; }} return 0;')
    assert "is not a number" in message


@pytest.mark.parametrize("body", ["return this.nope;", "return this.nope();", "return books.count();"])
def test_unknown_member_names_the_method(body):
    _check(body)
