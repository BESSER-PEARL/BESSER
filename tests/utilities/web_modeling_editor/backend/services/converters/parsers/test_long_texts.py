"""The parsers of texts a person or a file gives stay fast on a long text made to be slow, and read it as before."""
import time

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters.parsers.method_parser import parse_method
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.multiplicity_parser import parse_multiplicity
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.ocl_parser import _header_error
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.text_parser import (
    resolve_type_name, split_top_level,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

LONG = 100_000


@pytest.mark.parametrize("read, text", [
    (lambda text: split_top_level(text, ","), "'" + "\\'" * LONG),
    (lambda text: split_top_level(text, ","), '"' + '\\"' * LONG),
    (lambda text: split_top_level(text, ","), "(" * LONG),
    (lambda text: split_top_level(text, ","), "'\\!" + "'\\!" * LONG),
    (lambda text: resolve_type_name(text, []), "a" * LONG + "<"),
    (lambda text: resolve_type_name(text, []), "a" + " " * LONG + "!"),
    (lambda text: resolve_type_name(text, []), "a" + "<" * LONG),
    (parse_multiplicity, "1" + " " * LONG + "!"),
    (parse_multiplicity, "1.." + " " * LONG + "!"),
    (parse_multiplicity, "." * LONG),
    (_header_error, "def" + " " * LONG),
    (_header_error, "def " * LONG),
    (_header_error, " " * LONG + "context a" + " " * LONG + "!"),
    (_header_error, "context " + "a::" * LONG),
    (_header_error, "context a" + " " * LONG + "::"),
    (_header_error, "inv" + " " * LONG),
    (parse_method, "size()" + " a" + " " * LONG + "b"),
    (parse_method, "size() " + "{" * LONG),
    (parse_method, "size() " + "//\n" * LONG + "b"),
])
def test_a_long_text_made_to_be_slow_is_read_at_once(read, text):
    started = time.perf_counter()
    try:
        read(text)
    except (ValueError, ConversionError):
        pass
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize("text, parts", [
    ("a: str = 'x,y', b: int", ["a: str = 'x,y'", " b: int"]),
    (r"a = 'it\'s, ok', b", [r"a = 'it\'s, ok'", " b"]),
    ("it's, b", ["it's", " b"]),
    ("a = 'open, b", ["a = 'open", " b"]),
    (r"""a = 'open\', b = "x,y", c""", [r"a = 'open\'", ' b = "x,y"', " c"]),
    ("f(a, b), c", ["f(a, b)", " c"]),
    ("a) (, b", ["a) (", " b"]),
])
def test_quotes_and_brackets_keep_a_separator(text, parts):
    assert split_top_level(text, ",") == parts


@pytest.mark.parametrize("text, answer", [
    ("context Book def total: 3", "'def' is not supported"),
    ("context Book::price init : 3", "'init' is not supported"),
    ("context b : Book inv: b.pages > 0", "write 'context Book inv: ...' and use 'self' instead of 'b'"),
    ("context shop :: books::Book inv x: true", "without its package: 'context Book inv: ...'"),
    ("context Book inv 'one two': true", "one word, without quotes"),
    ("self.pages > 0", "does not contain a recognisable"),
])
def test_a_header_that_cannot_be_read_is_explained(text, answer):
    assert answer in _header_error(text)


@pytest.mark.parametrize("note", ["", " {query}", "  // counts them", " // see {query}"])
def test_a_note_after_a_method_is_left_out(note):
    assert parse_method("size(): int" + note)[1:] == ("size", [], "int")


@pytest.mark.parametrize("text", ["List<Book>", "list [Book]", "Book[]", "Book[0..*]"])
def test_a_collection_is_named_as_one(text):
    with pytest.raises(ValueError, match="not of a collection"):
        resolve_type_name(text, ["Book"])


@pytest.mark.parametrize("text", ["a<b>[c]", "a[b]<c>", "<Book>", "Book>"])
def test_other_texts_are_no_collection(text):
    with pytest.raises(ValueError, match="use a primitive type"):
        resolve_type_name(text, ["Book"])
