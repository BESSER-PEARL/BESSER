"""Comments are part of the language, and code that is not valid BAL is refused with its place.

ANTLR printed syntax errors on the server's stderr and recovered: the comment the editor seeds in every new
BAL method emptied the method, ``x = = 3;`` was read as ``x = 3;`` and whatever followed the closing brace was
dropped, all with a successful generation.
"""
import pytest

from besser.BUML.notations.action_language.ActionLanguageASTBuilder import parse_bal
from tests.generators.action_language.test_execution import _account, run

# What the editor writes into a new BAL method (getCodeTemplate in ClassEditPanel.tsx).
SEEDED = "def f() -> nothing {\n    // Add your implementation here\n}\n"


def test_the_code_the_editor_seeds_is_an_empty_method():
    assert parse_bal(*_account(), SEEDED).body.statements == []


@pytest.mark.parametrize("body", [
    "// Add your implementation here\nx = this.n + 1;\nreturn x;",
    "x = this.n + 1; // one more\nreturn x;",
    "x = this.n + 1;\n// between two statements\nreturn x;",
    "x = this.n + 1;\r\n// Windows line ends\r\nreturn x;",
    "/* over\n * two lines */ x = this.n /* inside */ + 1; return x; /**/",
    "x = this.n + 1; return x; // last",
])
def test_a_comment_changes_nothing(body):
    assert run(body) == 11


@pytest.mark.parametrize("code, error", [
    ("def f() -> int {\n  x = = 3;\n  return x;\n}", "line 2, column 7: unexpected '='"),
    ("def f() -> int {\n  x = 1\n  return x;\n}", "line 3, column 3: unexpected 'return'"),
    ("def f() -> int { return 1; } }", "line 1, column 30: unexpected '}'"),
    ("def f() -> int {\n  return 1;", "line 2, column 12: unexpected end of the code"),
    ("def f() -> int { if (this.active { return 1; } }", "line 1, column 34: missing ')' at '{'"),
    ('def f() -> str { return "open; }', "line 1, column 25: token recognition error"),
    ("def f() -> int { return 1 # 2; }", "line 1, column 27: token recognition error"),
])
def test_a_syntax_error_is_refused_with_its_place(code, error):
    with pytest.raises(ValueError) as refused:
        parse_bal(*_account(), code)
    assert "Method Account.f has errors in its code" in str(refused.value)
    assert error in str(refused.value)


@pytest.mark.parametrize("body", [
    "x = this.n + 1; return x", "if (this.active) { return this.n + 1 }; return 0;", "x = this.n + 1;; return x;",
])
def test_a_semicolon_too_few_at_the_end_or_too_many_is_no_error(body):
    """Saved methods have these, and they were generated as written."""
    assert run(body) == 11


def test_empty_code_is_refused_as_a_syntax_error():
    with pytest.raises(ValueError, match="of Account|Account\\."):
        parse_bal(*_account(), "")
