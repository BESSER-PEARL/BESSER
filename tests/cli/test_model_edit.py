"""``besser model``: change a domain model's ``.py`` file in place, one command per change.

Each test checks the file's text after the change: only the lines of the change differ, comments and
layout stay, and a change that cannot be made or makes the model invalid writes nothing.
"""

import difflib
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.cli.conftest import LIBRARY_MODEL

# The three ways a model file is written: inline sets (besser new), a variable per element with the
# attributes set afterwards (besser convert), and helper functions with wrapped sets (an agent's own).
INLINE = '''\
"""A library."""

from besser.BUML.metamodel.structural import (
    BinaryAssociation,
    Class,
    DomainModel,
    IntegerType,
    Multiplicity,
    Property,
    StringType,
)

# Classes and their attributes
library = Class(name="Library", attributes={
    Property(name="name", type=StringType),  # shown on the front page
})
book = Class(name="Book", attributes={
    Property(name="title", type=StringType),
    Property(name="pages", type=IntegerType),
})

# Associations
library_books = BinaryAssociation(name="library_books", ends={
    Property(name="library", type=library, multiplicity=Multiplicity(1, 1)),
    Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
})

# The model
library_model = DomainModel(
    name="Library",
    types={library, book},
    associations={library_books},
)
'''

VARIABLES = '''\
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType, Constraint

# Classes
Book = Class(name="Book")

# Book class attributes and methods
Book_title: Property = Property(name="title", type=StringType)
Book.attributes={Book_title}

rule = Constraint(name="titled", context=Book, language="OCL", expression="context Book inv titled: self.title <> ''")
domain_model = DomainModel(name="Shop", types={Book}, constraints={rule})
'''

HELPERS = '''\
from besser.BUML.metamodel.structural import Class, DomainModel, Enumeration, EnumerationLiteral, Property, StringType


def _enum(name, *literals):
    return Enumeration(name=name, literals={EnumerationLiteral(name=l) for l in literals})


Stage = _enum("Stage", "LEAD", "WON")
deal_title = Property(name="title", type=StringType)
deal_stage = Property(name="stage", type=Stage)
Deal = Class(name="Deal", attributes={deal_title, deal_stage})
crm = DomainModel(name="CRM", types={Stage, Deal})

COLUMNS = [("Title", deal_title)]  # what a GUI model would refer to
'''


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _changed_lines(before: str, after: str) -> tuple[list[str], list[str]]:
    """The lines removed from ``before`` and those added in ``after``."""
    diff = list(difflib.ndiff(before.splitlines(), after.splitlines()))
    return [line[2:] for line in diff if line.startswith("- ")], [line[2:] for line in diff if line.startswith("+ ")]


@pytest.fixture
def edit(besser, write, tmp_path):
    """Write ``text`` to model.py, run ``besser model ARGS`` on it, and return the run and the new text."""
    def run(text: str, *args, **kwargs):
        (tmp_path / "model.py").write_text(text, encoding="utf-8")
        result = besser("model", *args, **kwargs)
        return result, (tmp_path / "model.py").read_text(encoding="utf-8")
    return run


def test_an_attribute_goes_into_its_class_set_and_nothing_else_changes(edit):
    run, text = edit(INLINE, "add-attribute", "Book", "isbn:str", "subtitle:str?", output=None)

    assert run.returncode == 0
    assert run.stdout == "model.py: added Book.isbn:str, subtitle:str?\n"
    removed, added = _changed_lines(INLINE, text)
    assert removed == []
    assert added == ['    Property(name="isbn", type=StringType),',
                     '    Property(name="subtitle", type=StringType, is_optional=True),']
    assert text.index("isbn") > text.index('"pages"') and text.index("isbn") < text.index("# Associations")


def test_a_class_with_a_parent_and_an_association_follow_the_inline_style(edit, besser):
    _, text = edit(INLINE, "add-class", "Member", "joined:date", "--parent", "Book")
    run, text = edit(text, "add-association", "loans", "loans:Book[*]", "borrower:Member[0..1]")

    assert run.returncode == 0
    assert 'member = Class(name="Member", attributes={\n    Property(name="joined", type=DateType),\n})' in text
    assert "    types={library, book, member},\n" in text
    assert "    associations={library_books, loans},\n" in text
    assert "    generalizations={Generalization(general=book, specific=member)},\n" in text
    assert "    DateType,\n" in text and "    Generalization,\n" in text  # imported where the file imports
    info = besser("info", "model.py").stdout
    assert "class Member(Book): joined:date" in info
    assert "association loans: loans:Book[*] borrower:Member[0..1]" in info


def test_a_new_enumeration_is_defined_before_the_classes_that_use_it(edit, besser):
    _, text = edit(INLINE, "set-enum", "Genre", "NOVEL", "ESSAY")
    run, text = edit(text, "add-attribute", "Book", "genre:Genre=NOVEL")

    assert run.returncode == 0
    assert text.index("genre = Enumeration(") < text.index("# Classes and their attributes")
    assert '    Property(name="genre", type=genre, default_value="NOVEL"),\n' in text
    assert besser("validate", "model.py").returncode == 0


def test_set_enum_replaces_the_literals_in_place(edit):
    _, text = edit(INLINE, "set-enum", "Genre", "NOVEL", "ESSAY")
    run, text = edit(text, "set-enum", "Genre", "NOVEL", "POEM", output=None)

    assert run.stdout == "model.py: set Genre: NOVEL, POEM\n"
    assert 'literals={EnumerationLiteral(name="NOVEL"), EnumerationLiteral(name="POEM")}' in text


def test_a_literal_used_as_a_default_cannot_be_removed(edit):
    _, text = edit(INLINE, "set-enum", "Genre", "NOVEL", "ESSAY")
    _, text = edit(text, "add-attribute", "Book", "genre:Genre=NOVEL")
    run, after = edit(text, "set-enum", "Genre", "ESSAY")

    assert run.returncode == 2 and after == text
    assert "the default of Book.genre is a literal this removes" in run.stderr


EARLIER_NAMES = "# Earlier names, oldest first: the application renames them in its database too"


def test_rename_a_class_renames_its_variable_and_the_name_only(edit):
    run, text = edit(INLINE, "rename", "Book", "Volume", output=None)

    # The end named after the old class is named, with the command that renames it.
    assert run.stdout == ("model.py: renamed Book to Volume (variable book -> volume); ends still named after "
                          "Book: Library.books (rename Library.books volumes)\n")
    removed, added = _changed_lines(INLINE, text)
    assert removed == ['book = Class(name="Book", attributes={',
                       '    Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),',
                       '    types={library, book},']
    assert added == ['volume = Class(name="Volume", attributes={',
                     '    Property(name="books", type=volume, multiplicity=Multiplicity(0, "*")),',
                     '    types={library, volume},',
                     EARLIER_NAMES, 'library_model.renames = [("Book", "Volume")]']


@pytest.mark.parametrize("new_name, hint", [
    ("Category", "rename Library.books categories"),  # not 'categorys'
    ("Box", "rename Library.books boxes"),  # not 'boxs'
])
def test_the_hint_to_rename_an_end_spells_the_new_plural(edit, new_name, hint):
    run, _ = edit(INLINE, "rename", "Book", new_name, output=None)

    assert run.stdout.endswith(f"Library.books ({hint})\n")


def test_an_end_named_with_a_plural_in_ies_is_named_in_the_hint(edit):
    _, text = edit(INLINE, "rename", "Book", "Category")
    _, text = edit(text, "rename", "Library.books", "categories")
    run, _ = edit(text, "rename", "Category", "Topic", output=None)

    assert run.stdout.endswith("ends still named after Category: Library.categories "
                               "(rename Library.categories topics)\n")


def test_rename_an_attribute_updates_the_constraints_that_name_it(edit):
    run, text = edit(VARIABLES, "rename", "Book.title", "heading")

    assert run.returncode == 0
    assert 'Book_title: Property = Property(name="heading", type=StringType)' in text
    assert 'expression="context Book inv titled: self.heading <> \'\'")' in text


def test_the_variable_style_gets_a_variable_per_attribute(edit):
    run, text = edit(VARIABLES, "add-attribute", "Book", "price:float=9.5")

    assert run.returncode == 0
    _, added = _changed_lines(VARIABLES, text)
    assert added[1:] == ['Book_price = Property(name="price", type=FloatType, default_value=9.5)',
                         "Book.attributes={Book_title, Book_price}"]
    assert text.startswith("from besser.BUML.metamodel.structural import Class, DomainModel, Property, "
                           "StringType, Constraint, FloatType\n")


def test_an_element_a_helper_builds_is_changed_by_a_statement_after_it(edit, besser):
    run, text = edit(HELPERS, "set-enum", "Stage", "LEAD", "WON", "LOST")

    assert run.returncode == 0
    assert ('Stage = _enum("Stage", "LEAD", "WON")\nStage.literals = {EnumerationLiteral(name="LEAD"), '
            'EnumerationLiteral(name="WON"), EnumerationLiteral(name="LOST")}\n') in text
    assert "enumeration Stage: LEAD, WON, LOST" in besser("info", "model.py").stdout


def test_removing_what_other_code_uses_is_refused_with_the_lines(edit):
    run, text = edit(HELPERS, "remove", "Deal.title")

    assert run.returncode == 2 and text == HELPERS
    assert run.stderr == ("error: remove Deal.title: Deal.title is still used on line 14 of model.py: "
                          "change those lines first (model.py not changed)\n")


# A class whose variable is spelled as keyword arguments and attributes of the file are: none of those is a use.
SPELLED_AS_KEYWORDS = '''\
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

label = Class(name="Label", attributes={Property(name="text", type=StringType)})
book = Class(name="Book", attributes={Property(name="title", type=StringType)})
shop = DomainModel(name="Shop", types={label, book})
book.label = dict(label="spine")
'''


def test_a_name_spelled_like_the_variable_is_no_use_of_it(edit):
    # Before: refused, "'Label' is still used on line 7"; and a rename turned label= into tag=.
    run, text = edit(SPELLED_AS_KEYWORDS, "rename", "Label", "Tag")
    assert run.returncode == 0, run.stderr
    assert text.endswith(f'shop = DomainModel(name="Shop", types={{tag, book}})\n{EARLIER_NAMES}\n'
                         'shop.renames = [("Label", "Tag")]\nbook.label = dict(label="spine")\n')
    run, text = edit(SPELLED_AS_KEYWORDS, "remove", "Label")
    assert run.returncode == 0, run.stderr
    assert "types={book}" in text and 'book.label = dict(label="spine")' in text


def test_remove_a_class_takes_its_associations_along(edit, besser):
    run, text = edit(INLINE, "remove", "Library", output=None)

    assert run.stdout == "model.py: removed Library and association library_books\n"
    assert "library = Class(" not in text and "library_books" not in text and "type=library," not in text
    assert "    types={book},\n    associations=set(),\n" in text
    assert "# Classes and their attributes" in text  # comments stay
    assert besser("validate", "model.py").returncode == 0


def test_remove_an_attribute(edit):
    run, text = edit(INLINE, "remove", "Book.pages")

    assert run.returncode == 0
    removed, added = _changed_lines(INLINE, text)
    # IntegerType is no longer used: it leaves the import.
    assert removed == ['    IntegerType,', '    Property(name="pages", type=IntegerType),'] and added == []


def test_remove_the_only_item_written_in_its_set(edit):
    only = """\
from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Property, StringType
book = Class(name="Book", attributes={Property("title", StringType)})
shop = DomainModel(name="Shop", types={book}, associations={
    BinaryAssociation(name="sequel", ends={Property("before", book), Property("after", book)})})
"""
    run, text = edit(only, "remove", "sequel")
    assert run.returncode == 0, run.stderr
    assert "associations=set())\n" in text and "BinaryAssociation" not in text

    run, text = edit("""\
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
shop = DomainModel(name="Shop", types={Class(name="Book", attributes={Property("title", StringType)})})
""", "remove", "Book")
    assert run.returncode == 0, run.stderr
    assert 'shop = DomainModel(name="Shop", types=set())\n' in text


@pytest.mark.parametrize("example, cls", [("first_model.py", "Book"), ("map_model.py", "Store")])
def test_an_association_added_to_an_example_can_be_removed(edit, example, cls):
    source = (Path(__file__).parents[2] / "examples/documentation" / example).read_text(encoding="utf-8")
    run, text = edit(source, "add-association", "qzx", f"a1q:{cls}[1]", f"b1q:{cls}[*]")
    assert run.returncode == 0, run.stderr
    run, text = edit(text, "remove", "qzx")
    assert run.returncode == 0, run.stderr
    assert "qzx" not in text and "a1q" not in text


def test_a_class_goes_above_a_types_set_that_is_a_variable(edit, besser):
    run, text = edit("""\
from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Property, StringType
a = Class(name="A", attributes={Property("x", StringType)})
TYPES = {a}
ab = BinaryAssociation(name="ab", ends={Property("one", a), Property("two", a)})
shop = DomainModel(name="Shop", types=TYPES, associations={ab})
""", "add-class", "D", "q:str", "--parent", "A")
    assert run.returncode == 0, run.stderr
    assert "TYPES = {a, d}\n" in text and text.index("d = Class(") < text.index("TYPES")
    assert "class D(A): q:str" in besser("info", "model.py").stdout


def test_the_last_items_comment_stays_on_it_without_a_trailing_comma(edit):
    before = """\
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
book = Class(name="Book", attributes={
    Property("title", StringType),
    Property("isbn", StringType)  # printed on the back
})
shop = DomainModel(name="Shop", types={book})
"""
    run, text = edit(before, "add-attribute", "Book", "blurb:str", "author:str")
    assert run.returncode == 0, run.stderr
    assert text == before.replace('''    Property("isbn", StringType)  # printed on the back
''', '''    Property("isbn", StringType),  # printed on the back
    Property(name="blurb", type=StringType),
    Property(name="author", type=StringType),
''')


def test_methods_and_constraints(edit, besser):
    _, text = edit(INLINE, "add-method", "Book", "discount(rate:float) -> float")
    run, text = edit(text, "add-constraint", "Book", "self.pages > 0", "--name", "has_pages")

    assert run.returncode == 0
    info = besser("info", "model.py", "--class", "Book").stdout
    assert "  methods: discount(rate:float) -> float\n" in info
    assert "  constraints: has_pages: self.pages > 0\n" in info


def test_a_change_that_makes_the_model_invalid_writes_nothing(edit):
    run, text = edit(INLINE, "add-class", "Novel", "title:str", "--parent", "Book")

    assert run.returncode == 1 and text == INLINE
    assert "defines attribute 'title' which already exists in a parent class" in run.stderr
    assert "model.py not changed: the change makes the model invalid" in run.stderr


@pytest.mark.parametrize("args, message", [
    (("add-attribute", "Book", "isbn"), "'isbn' is not an attribute: write name:type"),
    (("add-attribute", "Book", "title:str"), "'title' exists already"),
    (("add-attribute", "Book", "year:Date"), "'Date' is not a type: did you mean date? write str, int, float, "
                                             "bool, date, datetime, time, timedelta, any, or an enumeration "
                                             "of Library (none)"),  # an attribute holds no class
    (("add-method", "Book", "lend(to:Reader) -> bool"), "'Reader' is not a type: write str, int, float, bool, "
                                                        "date, datetime, time, timedelta, any, or a class or "
                                                        "enumeration of Library (Book, Library)"),
    (("add-attribute", "Book", "price:decimal"), "'decimal' is not a type: write str, int,"),
    (("add-attribute", "Book", "isbn:String"), "did you mean str?"),
    (("add-attribute", "Shelf", "year:int"), "has no class named 'Shelf' (it has: Book, Library)"),
    (("add-association", "x", "a:Book", "b:Library[1]"), "'a:Book' is not an association end"),
    (("rename", "Book.nope", "x"), "Book has no member named 'nope'"),
    (("rename", "Book", "Library"), "'Library' is taken"),
])
def test_a_change_that_does_not_apply_says_why_and_writes_nothing(edit, args, message):
    run, text = edit(INLINE, *args)

    assert run.returncode == 2 and text == INLINE
    assert message in run.stderr


@pytest.mark.parametrize("args, command", [
    # Library is written before Book: its attribute would refer to a variable not yet defined.
    # Book has an end named library already: the suggested role is another.
    (("add-attribute", "Library", "featured:Book"),
     "besser model add-association library_featured library_featured:Library[*] featured:Book[1]"),
    (("add-attribute", "Book", "shelf:Library?"),
     "besser model add-association book_shelf book:Book[*] shelf:Library[0..1]"),
])
def test_an_attribute_typed_by_a_class_is_refused_with_the_association_to_add(edit, args, command):
    run, text = edit(INLINE, *args)

    assert run.returncode == 2 and text == INLINE
    assert "an attribute cannot hold a class" in run.stderr and command in run.stderr
    suggested, _ = edit(INLINE, *command.split()[2:])
    assert suggested.returncode == 0, suggested.stderr


def test_a_new_class_with_an_attribute_typed_by_a_class_is_refused(edit):
    run, text = edit(INLINE, "add-class", "Loan", "due:date", "book:Book")

    assert run.returncode == 2 and text == INLINE
    assert "besser model add-association loan_book loan:Loan[*] book:Book[1]" in run.stderr


def test_add_parent_makes_an_existing_class_specialize_another(edit, besser):
    _, text = edit(INLINE, "add-class", "Ebook", "format:str")
    run, after = edit(text, "add-parent", "Ebook", "Book", output=None)

    assert run.returncode == 0, run.stderr
    assert run.stdout == "model.py: made Ebook a Book\n"
    assert _changed_lines(text, after) == ([], [
        "    Generalization,", "    generalizations={Generalization(general=book, specific=ebook)},"])
    assert besser("info", "model.py", "--class", "Ebook", "--json").json["classes"][0]["parents"] == ["Book"]
    again, unchanged = edit(after, "add-parent", "Ebook", "Book")
    assert again.returncode == 2 and "Ebook is a Book already" in again.stderr and unchanged == after
    loop, _ = edit(after, "add-parent", "Book", "Ebook")
    assert loop.returncode == 2 and "a class cannot specialize itself" in loop.stderr


def test_an_association_end_is_named_by_its_association_too(edit, besser):
    # The association's name is how add-association and info name it.
    run, text = edit(INLINE, "rename", "library_books.books", "volumes", output=None)

    assert run.returncode == 0, run.stderr
    assert run.stdout == "model.py: renamed library_books.books to library_books.volumes\n"
    assert _changed_lines(INLINE, text)[1] == [
        '    Property(name="volumes", type=book, multiplicity=Multiplicity(0, "*")),',
        EARLIER_NAMES, 'library_model.renames = [("Library.books", "volumes")]']
    removed, text = edit(INLINE, "remove", "library_books.library")
    assert removed.returncode == 0, removed.stderr
    assert "library_books" not in text
    missing, _ = edit(INLINE, "rename", "loans.books", "x")
    assert missing.returncode == 2
    assert "nor an association (it has: library_books)" in missing.stderr


def test_batch_makes_every_change_in_one_write(edit, besser):
    changes = "# the new feature\nadd-class Tag label:str\n\nadd-association tagged tags:Tag[*] books:Book[*]\n"
    run, text = edit(INLINE, "batch", "-", stdin=changes, output=None)

    assert run.returncode == 0
    assert run.stdout == ("model.py: added class Tag with 1 attribute; added association tagged: tags:Tag[*] "
                          "books:Book[*]\n")
    assert "association tagged" in besser("info", "model.py").stdout


def test_batch_writes_nothing_when_one_change_fails(edit):
    run, text = edit(INLINE, "batch", "-", stdin="add-class Tag label:str\nrename Nope Other\n")

    assert run.returncode == 2 and text == INLINE
    assert "rename Nope Other: Library has no class" in run.stderr


@pytest.mark.parametrize("changes, holds", [
    ("set-enum Stage LEAD WON LOST\nrename Stage.WON CLOSED\n", "enumeration Stage: LEAD, CLOSED, LOST"),
    ("add-class Invoice number:str\nrename Invoice Bill\n", "class Bill: number:str"),
    ("remove Book.pages\nadd-attribute Book pages:int\n", "class Book: title:str, pages:int"),
])
def test_batch_checks_each_change_on_the_model_of_its_own_step(edit, besser, changes, holds):
    run, _ = edit(INLINE, "batch", "-", stdin=changes)

    assert run.returncode == 0, run.stderr
    assert holds in besser("info", "model.py").stdout


def test_an_invalid_batch_names_the_line_that_makes_the_model_invalid(edit, besser):
    """Before: "OCL constraint 'tag_rule_1' on Tag does not parse", in a batch of 25 lines, without the line."""
    run, text = edit(INLINE, "batch", "-", stdin='add-class Tag label:str\nadd-constraint Tag "self.label >"\n'
                                                "add-attribute Book isbn:str\n", output=None)

    assert run.returncode == 1 and text == INLINE
    assert run.stderr.startswith("error: add-constraint Tag \"self.label >\": OCL constraint 'tag_rule_1' on Tag "
                                 "does not parse:")
    # An error a later line repairs is none.
    repaired, _ = edit(INLINE, "batch", "-", stdin='add-constraint Book "self.pages >" --name bad\nremove bad\n')
    assert repaired.returncode == 0, repaired.stderr


@pytest.mark.parametrize("line, message", [
    ("add-class Tag label:str -h", "a batch line takes no -h ('besser model add-class --help')"),
    ("add-class Tag label:str --file other.py", "--file applies to the whole batch: give it before 'batch'"),
    ("add-class Tag label:str --use other", "--use applies to the whole batch"),
    ("add-class", "the following arguments are required: name"),
])
def test_a_batch_line_takes_no_help_and_no_option_of_the_whole_batch(edit, line, message):
    run, text = edit(INLINE, "batch", "-", stdin=f"add-attribute Book isbn:str\n{line}\n", output=None)

    assert run.returncode == 2 and text == INLINE and run.stdout == ""
    assert run.stderr.startswith("error: -: line 2: ") and message in run.stderr


def test_the_model_file_comes_from_besser_toml(besser, write, tmp_path):
    write("models/shop.py", LIBRARY_MODEL)
    write("besser.toml", 'model = "models/shop.py"\n[output.api]\ngenerator = "backend"\ndir = "api"\n')

    run = besser("model", "add-attribute", "Book", "isbn:str", output=None)

    assert run.stdout == "models/shop.py: added Book.isbn:str\n"


def test_json_reports_the_changes(edit):
    run, _ = edit(INLINE, "add-attribute", "Book", "isbn:str", "--json")

    assert run.json["ok"] is True and run.json["command"] == "model"
    assert run.json["changes"] == ["added Book.isbn:str"] and run.json["files"] == ["model.py"]


def test_windows_line_endings_are_kept(besser, tmp_path):
    (tmp_path / "model.py").write_bytes(INLINE.replace("\n", "\r\n").encode())

    run = besser("model", "add-attribute", "Book", "isbn:str")

    data = (tmp_path / "model.py").read_bytes()
    assert run.returncode == 0 and b'    Property(name="isbn", type=StringType),\r\n' in data
    assert b"\n" not in data.replace(b"\r\n", b"")


def test_mixed_line_endings_stay_on_their_lines(besser, tmp_path):
    lines = INLINE.splitlines()
    before = [f"{line}\r\n" if number % 3 else f"{line}\n" for number, line in enumerate(lines)]
    (tmp_path / "model.py").write_bytes("".join(before).encode())

    assert besser("model", "add-attribute", "Book", "isbn:str").returncode == 0

    after = (tmp_path / "model.py").read_bytes().decode().splitlines(keepends=True)
    assert [line for line in after if "isbn" not in line] == before


def test_a_file_with_carriage_return_line_ends_is_edited(besser, tmp_path):
    # Python ends a line at a lone "\r" too (old Mac line ends): the change lands where ast places it.
    (tmp_path / "model.py").write_bytes(INLINE.replace("\n", "\r").encode())

    run = besser("model", "add-attribute", "Book", "isbn:str")

    assert run.returncode == 0, run.stderr
    assert 'Property(name="isbn", type=StringType)' in (tmp_path / "model.py").read_text()
    assert "isbn:str" in besser("info", "model.py", "--class", "Book", output=None).stdout


@pytest.mark.parametrize("separator", ["\x0c", " ", "\x1c", "\x85"])
def test_a_character_python_does_not_end_a_line_with_does_not_shift_the_change(edit, separator):
    # A form feed (a page break) or a line separator pasted into a comment is no line end for Python.
    text = INLINE.replace("# Classes and their attributes", f"# Classes{separator} and their attributes")

    run, after = edit(text, "add-attribute", "Book", "isbn:str")
    renamed, renamed_text = edit(text, "rename", "Book", "Volume")

    assert run.returncode == 0, run.stderr
    assert after == text.replace('    Property(name="pages", type=IntegerType),\n',
                                 '    Property(name="pages", type=IntegerType),\n'
                                 '    Property(name="isbn", type=StringType),\n')
    assert renamed.returncode == 0, renamed.stderr
    assert _changed_lines(text, renamed_text)[1] == [
        'volume = Class(name="Volume", attributes={', '    Property(name="books", type=volume, '
        'multiplicity=Multiplicity(0, "*")),', '    types={library, volume},', EARLIER_NAMES,
        'library_model.renames = [("Book", "Volume")]']


def test_an_editor_json_file_is_refused(besser, write):
    write("project.json", {"project": {}})

    run = besser("model", "-f", "project.json", "add-class", "X")

    assert run.returncode == 2 and "'besser convert project.json -o model.py' first" in run.stderr


def test_adding_then_removing_a_class_gives_the_file_back(edit, besser):
    _, text = edit(INLINE, "add-class", "Member", "name:str")
    _, text = edit(text, "add-association", "loans", "loans:Book[*]", "borrower:Member[0..1]")
    run, text = edit(text, "remove", "Member")

    assert run.returncode == 0
    assert text == INLINE


# ── OCL: the constraints name members of the model ──────────────────────────


@pytest.fixture
def project(besser, tmp_path):
    """A project of 'besser init' (the starter's Library, Book and Author); returns a reader of model.py."""
    assert besser("init").returncode == 0
    return lambda: (tmp_path / "model.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("expression, reason", [
    ("self.weight > 0", "Property 'weight' not found in context 'Book'"),
    ("self.pages >>> 0", "line 1, column 42: Unexpected '>'"),
])
def test_a_constraint_that_does_not_parse_against_the_model_is_refused(besser, project, expression, reason):
    before = project()

    run = besser("model", "add-constraint", "Book", expression)

    assert run.returncode == 1 and project() == before
    assert "error: OCL constraint 'book_rule_1' on Book does not parse: " in run.stderr and reason in run.stderr
    assert "model.py not changed: the change makes the model invalid" in run.stderr


@pytest.mark.parametrize("expression, uses", [
    ("self.pages", "a value of type int"),  # what is left of: add-constraint Book self.pages > 0
    ("self.title", "a value of type str"),
    ("self.pages + 1", "a number"),
    ("self.authors->size()", "a number"),
    ("self.authors->select(a | a.name = '')", "a collection"),
    ("self.available and self.pages", "a value of type int"),
    ("if self.available then self.pages else 1 endif", "a value of type int"),
])
def test_an_invariant_that_is_no_condition_is_refused(besser, project, expression, uses):
    besser("model", "add-attribute", "Book", "available:bool")
    before = project()
    run = besser("model", "add-constraint", "Book", expression)
    assert run.returncode == 2 and project() == before, run.stdout
    assert f"'{expression}' is not a condition: it uses {uses} where true or false is expected" in run.stderr
    assert 'add-constraint Book "self.pages > 0"' in run.stderr


@pytest.mark.parametrize("expression", [
    "self.available", "available", "not self.available", "true", "self.anything", "self.fits()",
    "self.available implies self.pages > 0", "self.authors->forAll(a | a.name <> '')", "self.authors->notEmpty()",
    "self.authors->exists(a | a.active)", "self.authors->first().active", "self.oclIsTypeOf(Book)", "self.anything.oclAsType(Boolean)",
    "if self.available then self.pages > 0 else self.available endif",
])
def test_an_invariant_that_is_a_condition_is_taken(besser, project, expression):
    batch = ('add-attribute Book available:bool anything:any\nadd-attribute Author active:bool\n'
             'add-method Book "fits() -> bool"\n')
    assert besser("model", "batch", "-", stdin=batch).returncode == 0
    run = besser("model", "add-constraint", "Book", expression)
    assert run.returncode == 0 and "is not a condition" not in run.stdout + run.stderr, run.stderr


def test_validate_warns_of_an_invariant_that_is_no_condition(besser, write):
    write("model.py", LIBRARY_MODEL.replace("library_model = DomainModel(", '''
from besser.BUML.metamodel.structural import Constraint
rule = Constraint(name="odd", context=book, language="OCL", expression="self.pages")
library_model = DomainModel(constraints={rule}, '''))
    run = besser("validate", "model.py")
    assert run.returncode == 0
    assert ("OCL constraint 'odd' on Book is not a condition: it uses a value of type int where true or false is "
            "expected") in run.stdout


def test_validate_and_apply_refuse_a_constraint_that_names_no_member(besser, write, tmp_path):
    write("model.py", LIBRARY_MODEL.replace("library_model = DomainModel(", '''
from besser.BUML.metamodel.structural import Constraint
rule = Constraint(name="heavy", context=book, language="OCL", expression="context Book inv heavy: self.weight > 0")
library_model = DomainModel(constraints={rule}, '''))
    write("besser.toml", 'model = "model.py"\n[output.backend]\ngenerator = "backend"\ndir = "backend"\n')

    validated = besser("validate", "model.py")
    applied = besser("apply")

    assert validated.returncode == 1
    assert ("error: OCL constraint 'heavy' on Book does not parse: Property 'weight' not found in context 'Book'"
            in validated.stdout)
    assert applied.returncode == 1 and "nothing was generated: the model has validation errors" in applied.stderr
    assert not (tmp_path / "backend").exists()


def test_validate_ocl_reports_a_constraint_that_does_not_parse_once(besser, write):
    write("model.py", LIBRARY_MODEL.replace("library_model = DomainModel(", '''
from besser.BUML.metamodel.structural import Constraint
rule = Constraint(name="odd", context=book, language="OCL", expression="context Book inv odd: self.pages >>> 0")
library_model = DomainModel(constraints={rule}, '''))

    run = besser("validate", "model.py", "--ocl", "--json")

    assert run.json["exit_code"] == 1
    assert [error for error in run.json["errors"] if "odd" in error] == [
        error for error in run.json["errors"] if error.startswith("library_model: OCL constraint 'odd' on Book")]
    assert len(run.json["errors"]) == 1


def test_remove_refuses_a_member_a_constraint_uses(besser, project):
    besser("model", "add-constraint", "Book", "self.pages > 0")
    besser("model", "add-constraint", "Library", "self.books->forAll(b | b.title <> '')", "--name", "titled")
    before = project()

    attribute = besser("model", "remove", "Book.pages")
    navigated = besser("model", "remove", "Book.title")
    end = besser("model", "remove", "library_books")
    unused = besser("model", "remove", "Author.email")

    assert attribute.returncode == 2 and navigated.returncode == 2 and end.returncode == 2
    assert "constraint book_rule_1 uses Book.pages: remove it first (besser model remove book_rule_1); " \
        in attribute.stderr
    assert "constraint titled uses Book.title: remove it first (besser model remove titled)" in navigated.stderr
    assert "constraint titled uses Library.books: remove it first (besser model remove titled)" in end.stderr
    assert unused.returncode == 0 and project() == before.replace(
        '    Property(name="email", type=StringType),\n', "")


def test_rename_rewrites_the_names_a_constraint_navigates_and_no_quoted_text(besser, project, tmp_path):
    pytest.importorskip("fastapi")
    besser("model", "add-constraint", "Author", "self.name <> 'Book'")
    besser("model", "add-constraint", "Library", "self.name <> ''")
    besser("model", "add-constraint", "Library", "self.books->forAll(b | b.title <> self.name)", "--name", "titles")

    runs = [besser("model", "rename", "Library.name", "label"), besser("model", "rename", "Book", "Volume"),
            besser("model", "rename", "Volume.title", "heading"), besser("model", "rename", "titles", "unique")]
    applied = besser("apply")
    imported = subprocess.run([sys.executable, "-c", "import main_api"], cwd=tmp_path / "backend",
                              capture_output=True, text=True, check=False)

    assert [run.returncode for run in runs] == [0, 0, 0, 0]
    text = project()
    assert "expression=\"context Author inv author_rule_1: self.name <> 'Book'\"" in text
    assert "expression=\"context Library inv library_rule_1: self.label <> ''\"" in text
    assert ("expression=\"context Library inv unique: self.books->forAll(b | b.heading <> self.label)\""
            in text)
    assert applied.returncode == 0, applied.stderr
    assert imported.returncode == 0, imported.stderr


def test_rename_a_literal_renames_the_defaults_that_use_it(besser, project):
    besser("model", "set-enum", "Genre", "NOVEL", "POEM")
    besser("model", "add-attribute", "Book", "genre:Genre=NOVEL")

    renamed = besser("model", "rename", "Genre.NOVEL", "FICTION")
    removed = besser("model", "remove", "Genre.FICTION")

    assert renamed.returncode == 0
    assert 'Property(name="genre", type=genre, default_value="FICTION")' in project()
    assert "class Book: title:str, pages:int, release:date, genre:Genre='FICTION'" in besser("info", "model.py").stdout
    assert removed.returncode == 2
    assert "the default of Book.genre is FICTION: change it first" in removed.stderr
    assert besser("apply").returncode == 0


def test_validate_reports_a_default_that_is_no_literal_of_its_enumeration(besser, project, tmp_path):
    besser("model", "set-enum", "Genre", "NOVEL", "POEM")
    besser("model", "add-attribute", "Book", "genre:Genre=NOVEL")
    (tmp_path / "model.py").write_text(project().replace('default_value="NOVEL"', 'default_value="ESSAY"'),
                                       encoding="utf-8")

    run = besser("validate", "model.py")

    assert run.returncode == 1
    assert ("error: Attribute 'genre' of class 'Book' has the default 'ESSAY', which is not a literal of its "
            "enumeration 'Genre' (NOVEL, POEM).") in run.stdout


def test_a_method_without_code_says_what_its_route_answers(besser, model):
    plain = besser("model", "-f", model, "add-method", "Book", "lend() -> bool", output=None)
    # Before: "added Book.lend()", and a run read the generated router to learn that the route answers 501.
    assert plain.stdout == (
        "library.py: added Book.lend() without code: a generated backend answers 501 on POST "
        "/book/{book_id}/methods/lend/ until it has some (--code 'def lend(self, ...): ...', run on the object and "
        "saved)\n")
    coded = besser("model", "-f", model, "add-method", "Book", "archive()", "--code", "def archive(self): pass",
                   output=None)
    assert coded.stdout == "library.py: added Book.archive()\n"


def test_a_constraint_says_whether_a_generated_backend_enforces_it(besser, model):
    # Before: "added constraint ..." only, and a run wrote a test to see whether its rule gave 422.
    enforced = besser("model", "-f", model, "add-constraint", "Book", "self.pages >= 0", output=None)
    assert enforced.stdout.endswith("on Book; a generated backend enforces it (422 on create and update)\n")
    besser("model", "-f", model, "add-attribute", "Book", "sheets:int?", "--derived", output=None)
    computed = besser("model", "-f", model, "add-constraint", "Book", "self.sheets = self.pages / 2", output=None)
    assert computed.stdout.endswith("a generated backend computes the attribute from it, on every change of what it reads\n")
    other = besser("model", "-f", model, "add-constraint", "Book", "Book.allInstances()->size() < 10", output=None)
    assert other.stdout.endswith("a generated backend does not enforce this one: write the rule in extensions.py\n")


def test_an_operation_typed_as_a_command_is_run_as_one(besser, model):
    # Before: "invalid choice: 'add-attribute'" with the list of commands, and one more call.
    run = besser("add-attribute", "Book", "isbn:str", "-f", model, output=None)
    assert run.returncode == 0 and run.stdout == "library.py: added Book.isbn:str\n", run.stderr


def test_a_method_written_on_one_line_is_stored_on_two(besser, model, tmp_path):
    """Before: 'def shorten(self): self.pages = 1' was stored as written, the backend generator wrote a route
    with no body, and every test of the generated backend failed on the syntax error (a run lost three calls)."""
    run = besser("model", "-f", model, "add-method", "Book", "shorten()", "--code", "def shorten(self): self.pages = 1")
    assert run.returncode == 0, run.stderr
    namespace = {}
    exec(compile((tmp_path / model).read_text(encoding="utf-8"), model, "exec"), namespace)  # noqa: S102
    book = next(cls for cls in namespace["library_model"].get_classes() if cls.name == "Book")
    assert next(iter(book.methods)).code == "def shorten(self):" + chr(10) + "    self.pages = 1"
    refused = besser("model", "-f", model, "add-method", "Book", "broken()", "--code", "def broken(self) self.x")
    assert refused.returncode == 2 and "--code is not Python" in refused.stderr
    refused = besser("model", "-f", model, "add-method", "Book", "loose()", "--code", "x = 1")
    assert refused.returncode == 2 and "--code must be one function: 'def loose(self, ...): ...'" in refused.stderr


def test_an_attribute_optional_by_its_multiplicity_can_be_made_required(edit):
    """A lower bound of 0 makes an attribute optional. Before: set-attribute wrote no is_optional, the
    attribute stayed optional, and the command refused with 'the change did not land as expected'."""
    text = INLINE.replace('Property(name="pages", type=IntegerType)',
                          'Property(name="pages", type=IntegerType, multiplicity=Multiplicity(0, 1))')
    run, after = edit(text, "set-attribute", "Book.pages", ":int", output=None)

    assert run.returncode == 0, run.stderr
    assert run.stdout == "model.py: changed Book.pages from int? to int\n"
    removed, added = _changed_lines(text, after)
    assert removed == ['    Property(name="pages", type=IntegerType, multiplicity=Multiplicity(0, 1)),']
    assert added == ['    Property(name="pages", type=IntegerType),']


# ── set-attribute: who sets an attribute that exists ────────────────────────


def test_set_attribute_makes_an_attribute_that_exists_derived_or_read_only(edit, besser):
    # Before: "the following arguments are required: CHANGE", and --derived was an unknown argument: the
    # one way was 'remove', then 'add-attribute --derived', which takes the attribute's columns and cards
    # along. A session tried the flag, failed, and went reading the generated schemas.
    run, text = edit(INLINE, "set-attribute", "Book.pages", "--derived", output=None)

    assert run.returncode == 0, run.stderr
    assert run.stdout == "model.py: changed Book.pages from int to int (derived)\n"
    assert _changed_lines(INLINE, text) == (['    Property(name="pages", type=IntegerType),'],
                                            ['    Property(name="pages", type=IntegerType, is_derived=True),'])
    assert "class Book: title:str, pages:int (derived)" in besser("info", "model.py").stdout

    # With a change of its type, ? or default in the same command, and the other flag.
    run, both = edit(text, "set-attribute", "Book.pages", ":int?", "--no-derived", "--read-only", output=None)
    assert run.stdout == "model.py: changed Book.pages from int (derived) to int? (read-only)\n", run.stderr
    assert '    Property(name="pages", type=IntegerType, is_optional=True, is_read_only=True),\n' in both
    assert "is_derived" not in both

    run, plain = edit(both, "set-attribute", "Book.pages", ":int", "--no-read-only", output=None)
    assert run.stdout == "model.py: changed Book.pages from int? (read-only) to int\n", run.stderr
    assert plain == INLINE


def test_a_text_attribute_takes_the_most_characters_it_holds(edit, besser):
    """``str(50)``, as the editor's canvas shows it."""
    run, text = edit(INLINE, "add-attribute", "Book", "isbn:str(13)", "shelf:str(4)?=A1")
    assert run.stdout == "model.py: added Book.isbn:str(13), shelf:str(4)?=A1\n"
    assert 'name="isbn", type=StringType, max_length=13)' in text
    assert 'name="shelf", type=StringType, max_length=4, is_optional=True, default_value="A1")' in text
    assert "isbn:str(13), shelf:str(4)?='A1'" in besser("info", "model.py").stdout

    for path, change, said in [
        ("Book.isbn", ":str(20)", "from str(13) to str(20)"),
        ("Book.shelf", "=", "from str(4)?=A1 to str(4)?"),  # the length stays
        ("Book.isbn", ":int", "from str(20) to int"),
        ("Book.shelf", ":str", "from str(4)? to str"),
    ]:
        run, text = edit(text, "set-attribute", path, change)
        assert run.returncode == 0 and said in run.stdout, run.stderr
    assert "max_length" not in text

    for spec, said in [("copies:int(5)", "only a str has a length"), ("code:str(0)", "at least 1")]:
        refused, after = edit(text, "add-attribute", "Book", spec)
        assert refused.returncode == 2 and said in refused.stderr and after == text


def test_a_number_takes_its_digits_and_how_many_are_after_the_point(edit, besser):
    """``float(10,2)`` sets the precision and the scale, ``float(5)`` means no digits after the point."""
    run, text = edit(INLINE, "add-attribute", "Book", "price:float(10,2)=9.5", "stars:float(1)?", "weight:float")
    assert run.stdout == "model.py: added Book.price:float(10,2)=9.5, stars:float(1,0)?, weight:float\n"
    assert 'Property(name="price", type=FloatType, precision=10, scale=2, default_value=9.5)' in text
    assert 'Property(name="stars", type=FloatType, precision=1, scale=0, is_optional=True)' in text
    assert "price:float(10,2)=9.5, stars:float(1,0)?, weight:float" in besser("info", "model.py").stdout
    shown = {attribute["name"]: attribute for attribute in next(
        cls for cls in besser("info", "model.py", "--json").json["models"][0]["classes"] if cls["name"] == "Book")["attributes"]}
    assert (shown["price"]["precision"], shown["price"]["scale"]) == (10, 2) and "precision" not in shown["weight"]

    for path, change, said in [
        ("Book.price", ":float(12, 3)", "from float(10,2)=9.5 to float(12,3)=9.5"),
        ("Book.price", "=", "from float(12,3)=9.5 to float(12,3)"),  # the digits stay
        ("Book.weight", ":float(6)?", "from float to float(6,0)?"),
        ("Book.price", ":float", "from float(12,3) to float"),
        ("Book.weight", ":int", "from float(6,0)? to int"),
        ("Book.stars", ":str(4)", "from float(1,0)? to str(4)"),
        ("Book.stars", ":float(3,1)", "from str(4) to float(3,1)"),
    ]:
        run = besser("model", "set-attribute", path, change)
        assert run.returncode == 0 and said in run.stdout, run.stderr
    assert "price:float, stars:float(3,1), weight:int" in besser("info", "model.py").stdout


@pytest.mark.parametrize("spec, said", [
    ("price:float(2,5)", "The scale of 'price' must be between 0 and its precision (2); got 5."),
    ("price:float(0)", "The precision of 'price' must be at least 1; got 0."),
    ("price:float(5,-1)", "The scale of 'price' must be between 0 and its precision (5); got -1."),
    ("price:int(10,2)", "'int(10,2)' is not a type"), ("price:str(10,2)", "'str(10,2)' is not a type"),
])
def test_digits_that_a_number_cannot_have_are_refused(edit, besser, spec, said):
    run, text = edit(INLINE, "add-attribute", "Book", spec)
    assert run.returncode == 2 and said in run.stderr and "price" in run.stderr and text == INLINE
    run = besser("model", "set-attribute", "Book.pages", spec.removeprefix("price"))
    assert run.returncode == 2 and said.replace("price", "pages") in run.stderr


def test_set_attribute_sets_the_flag_where_the_file_writes_the_attribute(edit):
    # An attribute with a variable of its own (besser convert), and a batch line.
    run, text = edit(VARIABLES, "batch", stdin="set-attribute Book.title --read-only\n", output=None)

    assert run.stdout == "model.py: changed Book.title from str to str (read-only)\n", run.stderr
    assert 'Book_title: Property = Property(name="title", type=StringType, is_read_only=True)\n' in text
    # A flag the file sets after the constructor is changed there.
    later = VARIABLES.replace("Book.attributes={Book_title}", "Book_title.is_derived = True\nBook.attributes={Book_title}")
    run, text = edit(later, "set-attribute", "Book.title", "--no-derived", output=None)
    assert run.stdout == "model.py: changed Book.title from str (derived) to str\n", run.stderr
    assert "Book_title.is_derived = False\n" in text


@pytest.mark.parametrize("arguments, said", [
    (("--no-derived",), "Book.pages is not derived already"),
    (("--read-only", "--no-read-only"), "Book.pages is not read-only already"),
    ((), "nothing to change: write :type, :type? (optional), =default, = (no default), --derived, --read-only"),
    ((":int", "--derived"), "Book.pages is int already"),
])
def test_set_attribute_refuses_a_flag_that_changes_nothing(edit, arguments, said):
    run, text = edit(INLINE, "set-attribute", "Book.pages", *arguments)

    assert run.returncode == 2 and said in run.stderr, run.stderr
    assert text == INLINE
    run, text = edit(INLINE.replace("type=IntegerType)", "type=IntegerType, is_derived=True)"),
                     "set-attribute", "Book.pages", "--derived")
    assert run.returncode == 2 and "Book.pages is derived already" in run.stderr


def test_a_rename_run_twice_says_it_was_made(edit):
    # Before: "Library has no class ... named 'Book'" only; a session that re-ran a rename (to add
    # --keep-pages) then read the whole model file and edited it by hand.
    _, text = edit(INLINE, "rename", "Book", "Volume")
    run, after = edit(text, "rename", "Book", "Volume", "--keep-pages")

    assert run.returncode == 2 and after == text
    assert run.stderr == ("error: rename Book Volume --keep-pages: Library has no class, enumeration, association or "
                          "constraint named 'Book'; Volume is there: this rename was made already (a rename runs "
                          "once) (model.py not changed)\n")
    _, text = edit(text, "rename", "Volume.title", "heading")
    run, _ = edit(text, "rename", "Volume.title", "heading")
    assert "; Volume.heading is there: this rename was made already" in run.stderr
    # A name that never was is still only unknown.
    run, _ = edit(text, "rename", "Shelf", "Rack")
    assert run.returncode == 2 and "was made already" not in run.stderr


METHODS = VARIABLES.replace(
    "Constraint\n", "Constraint, Generalization, Method, Parameter\n", 1).replace(
    "Book.attributes={Book_title}\n", '''\
Book_summary: Method = Method(name="summary", type=StringType, code="""def summary(self):
    title = self.title  # as shown
    return title + self.shop.title
""")
Book.attributes={Book_title}
Book.methods={Book_summary}
Novel = Class(name="Novel", methods={
    Method(name="pitch", code="def pitch(self, other: Book):\\n    return self.title + self.summary()"),
})
Shop = Class(name="Shop", attributes={Property(name="title", type=StringType)}, methods={
    Method(name="sign", code="def sign(self):\\n    return self.title"),
})
''').replace("types={Book}", "types={Book, Novel, Shop}, generalizations={Generalization(general=Book, specific=Novel)}")


def test_a_rename_is_followed_by_the_code_of_the_methods(edit):
    """The backend runs a method's code: left on the old name, its route answered 500 (no attribute 'title')."""
    run, text = edit(METHODS, "rename", "Book.title", "heading")

    assert run.returncode == 0, run.stderr
    assert run.stdout.endswith("; and in the code of Book.summary, Novel.pitch\n")
    assert '''code="""def summary(self):\n    title = self.heading  # as shown\n    return title + self.shop.title\n""")''' in text
    assert r'code="def pitch(self, other: Book):\n    return self.heading + self.summary()"' in text
    assert r'code="def sign(self):\n    return self.title"' in text  # another class's own title
    # A member of another object cannot be told apart: named, not changed.
    assert run.stderr == ("warning: the code of method Book.summary still has 'title': if it means Book.title, change "
                          "it to heading there\n")

    run, text = edit(METHODS, "rename", "Book.summary", "outline")
    assert run.returncode == 0 and run.stderr == ""
    assert 'name="outline"' in text and '"""def outline(self):' in text and "self.outline()" in text

    run, text = edit(METHODS, "rename", "Book", "Volume")
    assert run.returncode == 0 and run.stderr == ""
    assert "def pitch(self, other: Volume)" in text


def test_removing_a_member_names_the_methods_that_use_it(edit):
    run, _ = edit(METHODS.replace(", constraints={rule}", ""), "remove", "Book.title")

    assert run.returncode == 0, run.stderr
    assert run.stderr == ("warning: the code of method Book.summary still uses Book.title\n"
                          "warning: the code of method Novel.pitch still uses Book.title\n")


COMMENTED = '''from besser.BUML.metamodel.structural import (
    Class, DomainModel, Enumeration, EnumerationLiteral, IntegerType, Property, StringType,
)

genre = Enumeration(name="Genre", literals={  # what the shop sells
    EnumerationLiteral(name="NOVEL"),  # long prose
    # poems of any kind

    EnumerationLiteral(name="POEM"),
    EnumerationLiteral(name="PLAY")  # for the stage
    # more to come
})
book = Class(name="Book", attributes={
    # what the cover says
    Property(name="title", type=StringType),
    Property(name="pages", type=IntegerType),  # without the index
    Property(name="genre", type=genre)})
shop = DomainModel(name="Shop", types={book, genre})
'''


def _comments(text):
    return [line[line.index("#"):] for line in text.splitlines() if "#" in line]


@pytest.mark.parametrize("arguments, removed, added", [
    (["set-enum", "Genre", "NOVEL", "POEM", "PLAY", "ESSAY"], ['    EnumerationLiteral(name="PLAY")  # for the stage'],
     ['    EnumerationLiteral(name="PLAY"),  # for the stage', '    EnumerationLiteral(name="ESSAY"),']),
    (["add-screen", "Book"], ['    Property(name="title", type=StringType),',
                              '    Property(name="pages", type=IntegerType),  # without the index',
                              '    Property(name="genre", type=genre)})'], None),
])
def test_a_change_keeps_the_comments_of_what_it_rewrites(edit, arguments, removed, added):
    """Both wrote the whole set again, without the comments in it."""
    run, text = edit(COMMENTED, *arguments)

    assert run.returncode == 0 and [c for c in _comments(text) if c in _comments(COMMENTED)] == _comments(COMMENTED)
    assert _changed_lines(COMMENTED, text)[0] == removed
    if added is not None:
        assert _changed_lines(COMMENTED, text)[1] == added
    else:
        assert "    # what the cover says\n    book_title,\n    book_pages,  # without the index\n    book_genre})" in text


def test_reordered_literals_take_their_comments_along(edit):
    _, text = edit(COMMENTED, "set-enum", "Genre", "PLAY", "ESSAY", "NOVEL")

    assert text[text.index("genre ="):text.index("book =")] == '''genre = Enumeration(name="Genre", literals={  # what the shop sells
    # poems of any kind

    EnumerationLiteral(name="PLAY"),  # for the stage
    EnumerationLiteral(name="ESSAY"),
    EnumerationLiteral(name="NOVEL"),  # long prose
    # more to come
})
'''


@pytest.mark.parametrize("path, left", [
    ("A.x", '{\n    # about y\n    Property(name="y", type=IntegerType)})'),
    ("A.y", '{Property(name="x", type=IntegerType),  # about x\n    # about y\n})'),
])
def test_a_removed_item_leaves_the_comments_of_its_neighbour(edit, path, left):
    _, text = edit('''from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property
a = Class(name="A", attributes={Property(name="x", type=IntegerType),  # about x
    # about y
    Property(name="y", type=IntegerType)})
model = DomainModel(name="H", types={a})
''', "remove", path)

    assert f"attributes={left}\nmodel" in text


def test_a_class_with_the_name_of_a_gui_class_gets_a_screen(edit, besser, tmp_path):
    """The variable is the class's name, as the editor writes it: the screen was built with the model's Table."""
    source = COMMENTED.replace("book", "Table").replace('"Book"', '"Table"')
    run, text = edit(source, "add-screen", "Table")
    assert run.returncode == 0, run.stderr
    assert "Table as GuiTable" in text and besser("validate", "model.py").returncode == 0

    # The next commands find the table written with that name.
    for change in (["add-class", "Menu", "label:str", "--screen"], ["add-attribute", "Table", "weight:int"],
                   ["rename", "Table.pages", "sheets"], ["remove", "Table.title"]):
        run = besser("model", *change)
        assert run.returncode == 0, run.stderr
    written = (tmp_path / "model.py").read_text(encoding="utf-8")
    columns = written[written.index("= GuiTable("):written.index("DataBinding(domain_concept=Table")]
    assert re.findall(r'label="(\w+)"', columns) == ["Sheets", "Genre", "Weight"]


def test_names_can_start_with_any_letter(edit, besser):
    run, _ = edit(COMMENTED, "add-class", "Été", "âge:int", "code:str")
    changes = (["rename", "Été.code", "étiquette"], ["add-association", "saisons", "étés:Été[*]", "livre:Book[1]"],
               ["set-enum", "Genre", "NOVEL", "POEM", "PLAY", "ÉPOPÉE"], ["add-screen", "Été"],
               ["add-card", "Étés", "Total", "sum:Été.âge", "--where", "âge >= 3"])

    assert run.returncode == 0
    for change in changes:
        run = besser("model", *change)
        assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("arguments", [
    ["add-attribute", "Book", "code:str(3)=abcd"], ["set-attribute", "Book.title", ":str(3)=abcd"]])
def test_a_default_longer_than_the_attribute_is_refused(edit, arguments):
    run, text = edit(COMMENTED, *arguments)

    assert run.returncode == 2 and "'abcd' has 4 characters, and the attribute takes at most 3 (str(3))" in run.stderr
    assert text == COMMENTED


@pytest.mark.parametrize("kind", ["object", "project"])
@pytest.mark.parametrize("path, name, before, after", [
    ("Book.title", "heading", '.attributes(title="Dune"', '.attributes(heading="Dune"'),
    ("Library.books", "volumes", "city_library.books = {", "city_library.volumes = {"),
])
def test_a_rename_follows_into_the_objects_of_the_starters(besser, tmp_path, kind, path, name, before, after):
    besser("new", "model.py", "--kind", kind, "--no-agent-files")
    file = tmp_path / "model.py"
    assert before in file.read_text(encoding="utf-8")

    run = besser("model", "rename", path, name)

    text = file.read_text(encoding="utf-8")
    assert run.returncode == 0, run.stderr
    assert after in text and before not in text and besser("validate", "model.py", "--ocl").returncode == 0


def test_a_rename_follows_into_builder_links_inherited_attributes_and_literals(edit):
    source = '''from besser.BUML.metamodel.object import ObjectModel
from besser.BUML.metamodel.structural import *
genre = Enumeration(name="Genre", literals={EnumerationLiteral(name="NOVEL"), EnumerationLiteral(name="POEM")})
thing = Class(name="Thing", is_abstract=True, attributes={Property(name="code", type=StringType)})
book = Class(name="Book", attributes={Property(name="genre", type=genre)})
shelf = Class(name="Shelf", attributes={Property(name="code", type=StringType)})
holds = BinaryAssociation(name="holds", ends={
    Property(name="shelf", type=shelf, multiplicity=Multiplicity(0, 1)),
    Property(name="books", type=book, multiplicity=Multiplicity(0, "*"))})
domain = DomainModel(name="Shop", types={thing, book, shelf, genre}, associations={holds},
                     generalizations={Generalization(general=thing, specific=book)})
dune = book("dune").attributes(code="d", genre=genre.NOVEL).build()
top = shelf("top").attributes(code="books").link(dune, "books").build()
objects = ObjectModel(name="Objects", objects={dune, top})
'''
    for path, name in (("Thing.code", "ref"), ("Shelf.books", "volumes"), ("Genre.NOVEL", "PROSE")):
        run, source = edit(source, "rename", path, name)
        assert run.returncode == 0, run.stderr

    assert 'dune = book("dune").attributes(ref="d", genre=genre.PROSE).build()' in source
    assert 'top = shelf("top").attributes(code="books").link(dune, "volumes").build()' in source


def test_an_object_takes_no_text_longer_than_its_attribute(besser, tmp_path):
    besser("new", "model.py", "--kind", "object", "--no-agent-files")
    assert besser("model", "set-attribute", "Book.title", ":str(4)").returncode == 0

    run = besser("model", "set-element", "dune", "title=Dune II")
    assert run.returncode == 2 and "'Dune II' has 7 characters, and the attribute takes at most 4" in run.stderr
    run = besser("model", "set-attribute", "Book.title", ":str(3)")
    assert run.returncode == 2 and "has 4 characters, and the attribute takes at most 3" in run.stderr


@pytest.mark.parametrize("change, said", [
    (("add-attribute", "Book", "price:float(5,2)=12345.6"), "Book.price: 12345.6 has too many digits"),
    (("add-attribute", "Book", "price:float(5,2)=2.345"),
     "at most 3 before the decimal point and 2 after it (float(5,2))"),
    (("set-attribute", "Book.pages", ":float(2)=300"), "Book.pages: 300 has too many digits"),
])
def test_a_default_with_more_digits_than_the_attribute_is_refused(edit, change, said):
    """It was taken without a word: the app then stored 2.345 as 2.35."""
    run, text = edit(INLINE, *change)
    assert run.returncode == 2 and said in run.stderr and text == INLINE


def test_a_default_that_the_new_digits_do_not_fit_is_refused(edit, besser, tmp_path):
    run, text = edit(INLINE, "add-attribute", "Book", "price:float=12345.6", "sum:float(10,2)=0.30000000000000004")
    assert run.returncode == 0  # and of 0.1 + 0.2 the 15 digits count that a float keeps
    refused = besser("model", "set-attribute", "Book.price", ":float(5,2)")
    assert refused.returncode == 2 and "Book.price: 12345.6 has too many digits" in refused.stderr
    assert (tmp_path / "model.py").read_text() == text


def test_another_change_of_an_attribute_whose_default_does_not_fit_is_made(edit, besser, write):
    """A model from elsewhere can have such a default: ``besser validate`` warns, and the attribute can still change."""
    _, text = edit(INLINE, "add-attribute", "Book", "price:float(5,2)=2.5")
    write("model.py", text.replace("default_value=2.5", "default_value=12345.6"))
    assert "does not fit its precision and scale (5, 2)" in besser("validate", "model.py").stdout
    assert besser("model", "set-attribute", "Book.price", "--read-only").returncode == 0
