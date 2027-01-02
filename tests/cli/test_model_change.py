"""``besser model``: change an element in place (an attribute, an association end, a class's parents),
and the checks that keep a change from being accepted wrong (defaults, enumeration literals in OCL).

Each in-place change is checked on the file's text (only the changed element's lines differ) and where
it shows: ``besser validate --ocl`` passes and the generated backend imports and applies it.
"""

import difflib
import json
import os
import subprocess
import sys
import textwrap

import pytest

STARTER_BOOK = (
    'book = Class(name="Book", attributes={\n'
    '    Property(name="title", type=StringType),\n'
    '    Property(name="pages", type=IntegerType),\n'
    '    Property(name="release", type=DateType),\n'
    '})\n'
)


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _changed_lines(before: str, after: str) -> tuple[list[str], list[str]]:
    """The lines removed from ``before`` and those added in ``after``."""
    diff = list(difflib.ndiff(before.splitlines(), after.splitlines()))
    return [line[2:] for line in diff if line.startswith("- ")], [line[2:] for line in diff if line.startswith("+ ")]


@pytest.fixture
def project(besser, tmp_path):
    """A project of 'besser init' (the starter's Library, Book and Author); returns a reader of model.py."""
    assert besser("init").returncode == 0
    return lambda: (tmp_path / "model.py").read_text(encoding="utf-8")


@pytest.fixture
def change(besser):
    """Run ``besser model ARGS``; check it succeeded with one line and return that line."""
    def run(*args, stdin=""):
        result = besser("model", *args, stdin=stdin, output=None)
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(result.stdout.splitlines()) == 1, result.stdout
        return result.stdout.strip()
    return run


@pytest.fixture
def refused(besser, tmp_path):
    """Run ``besser model ARGS``; check it was refused (exit 2) and wrote nothing; return its message."""
    def run(*args, stdin=""):
        before = (tmp_path / "model.py").read_bytes()
        result = besser("model", *args, stdin=stdin)
        assert result.returncode == 2, result.stdout + result.stderr
        assert (tmp_path / "model.py").read_bytes() == before
        return result.stderr
    return run


# ── defaults are literals of their attribute's type ─────────────────────────


@pytest.mark.parametrize("attribute, message", [
    # Accepted before, and the backend then wrote default='now' on a Date column.
    ("created:date=now", "default 'now' is not a date (e.g. 2024-01-31). For 'now', name it created_at or updated_at "
                         "(no default): the backend stamps those itself"),
    ("created:date=2024-02-31", "default '2024-02-31' is not a date (e.g. 2024-01-31)"),
    ("opened:datetime=10:00", "default '10:00' is not a datetime (e.g. 2024-01-31T10:00)"),
    ("at:time=noon", "default 'noon' is not a time (e.g. 10:00)"),
    ("loan:timedelta=P1D", "a timedelta attribute takes no default"),
    ("copies:int=1.5", "default '1.5' is not an int (a whole number, e.g. 0)"),  # accepted before
    ("copies:int=true", "default 'true' is not an int"),
    ("price:float=cheap", "default 'cheap' is not a number (e.g. 0.5)"),
    ("lent:bool=1", "default '1' is not true or false"),
])
def test_a_default_that_is_no_literal_of_its_type_is_refused(project, refused, attribute, message):
    assert message in refused("add-attribute", "Book", attribute)


def test_a_default_of_an_enumeration_names_its_literals(project, change, refused):
    change("set-enum", "Genre", "NOVEL", "POEM")

    assert "default 'ESSAY' is not a literal of Genre (NOVEL, POEM)" in refused("add-attribute", "Book",
                                                                                 "genre:Genre=ESSAY")


def test_the_defaults_the_backend_applies_are_accepted(project, change):
    line = change("add-attribute", "Book", "copies:int=1", "price:float=2", "lent:bool=false", "note:str=now",
                  "created_at:datetime")

    assert line == ("model.py: added Book.copies:int=1, price:float=2, lent:bool=false, note:str=now, "
                    "created_at:datetime")


@pytest.mark.parametrize("typed, stored", [
    # Read as Python before: "1.5", "(1, 2)", "16", "1000.0" and "False" were stored, and the answer said 1.50.
    ("1.50", "1.50"), ("1,2", "1,2"), ("0x10", "0x10"), ("1e3", "1e3"), ("false", "false"),
    ("'1.50'", "1.50"), ('"a b"', "a b"), ("007", "007"), ("it's", "it's"), ("", ""),
])
def test_the_default_of_a_text_is_stored_as_typed(project, change, typed, stored):
    code = f'type=StringType, default_value={json.dumps(stored)})'

    assert change("add-attribute", "Book", f"code:str={typed}") == f"model.py: added Book.code:str={typed}"
    assert f'Property(name="code", {code}' in project()
    change("add-attribute", "Book", "other:str=x")
    if typed:  # '=' alone drops a default
        change("set-attribute", "Book.other", f"={typed}")
        assert f'Property(name="other", {code}' in project()
    change("add-method", "Book", f"tag(code:str={typed.replace(',', ';')})")
    assert f'Parameter(name="code", {code.replace(",2", ";2")}' in project()


def test_the_defaults_of_the_other_types_are_stored_as_values(project, change):
    change("add-attribute", "Book", "a:int=0x10", "b:float=0.50", "c:float=2", "d:bool=False", "e:date='2024-01-31'",
           "f:time=10:00")

    text = project()
    for stored in ("16", "0.5", "2", "False", '"2024-01-31"', '"10:00:00"'):
        assert f"default_value={stored})" in text


# ── the generated backend, run on the changed model ─────────────────────────

# Creates a library and an author, then POSTs the book of argv[1] (JSON); prints the status and the body.
_POST_BOOK = '''
import json, sys
from fastapi.testclient import TestClient
import main_api


def ident(body):
    return body.get("id") or next(v["id"] for v in body.values() if isinstance(v, dict) and "id" in v)


with TestClient(main_api.app) as client:
    library = ident(client.post("/library/", json={"name": "L", "address": "A"}).json())
    author = ident(client.post("/author/", json={"name": "N", "email": "e"}).json())
    book = json.loads(sys.argv[1])
    book.setdefault("library", library)
    book.setdefault("authors", [author])
    response = client.post("/book/", json=book)
    body = response.json()
    print(json.dumps({"status": response.status_code, "book": body.get("book", body)}))
'''


@pytest.fixture
def post_book(besser, tmp_path):
    """Check model.py with 'validate --ocl', generate the backend from it, run its API on a new SQLite
    database, POST a book (dict) and return the status and the book the API answers."""
    pytest.importorskip("fastapi")
    count = iter(range(100))

    def run(book: dict) -> tuple[int, dict]:
        validated = besser("validate", "model.py", "--ocl")
        assert validated.returncode == 0, validated.stdout + validated.stderr
        out = tmp_path / f"api{next(count)}"
        generated = besser("generate", "backend", "model.py", "-o", out.name)
        assert generated.returncode == 0, generated.stdout + generated.stderr
        (out / "post_book.py").write_text(_POST_BOOK, encoding="utf-8")
        env = {**os.environ, "DATABASE_URL": f"sqlite:///{(out / 'test.db').as_posix()}"}
        process = subprocess.run([sys.executable, "post_book.py", json.dumps(book)], cwd=out, env=env,
                                 capture_output=True, text=True, timeout=120, check=False)
        assert process.returncode == 0, process.stderr[-3000:]
        answer = json.loads(process.stdout.strip().splitlines()[-1])
        return answer["status"], answer["book"]
    return run


BOOK = {"title": "Dune", "pages": 412, "release": "1965-08-01"}


# ── set-attribute ───────────────────────────────────────────────────────────


def test_set_attribute_changes_the_line_of_the_attribute_only(project, change):
    before = project()

    line = change("set-attribute", "Book.pages", ":int?=0")

    assert line == "model.py: changed Book.pages from int to int?=0"
    assert _changed_lines(before, project()) == (
        ['    Property(name="pages", type=IntegerType),'],
        ['    Property(name="pages", type=IntegerType, is_optional=True, default_value=0),'])
    assert change("set-attribute", "Book.pages", "=") == "model.py: changed Book.pages from int?=0 to int?"
    # The add-attribute notation with the attribute's own name is taken too.
    assert change("set-attribute", "Book.pages", "pages:int") == "model.py: changed Book.pages from int? to int"
    assert project() == before


def test_the_backend_applies_a_date_a_datetime_and_a_time_default(project, change, post_book):
    """They were refused: the backend once failed on such a default."""
    line = change("add-attribute", "Book", "joined:date=2024-01-31", "opened:datetime=2024-01-31", "at:time=10:00")
    assert line == "model.py: added Book.joined:date=2024-01-31, opened:datetime=2024-01-31, at:time=10:00"
    # In the form every generator reads, whatever ISO form was typed
    assert 'default_value="2024-01-31T00:00:00"' in project() and 'default_value="10:00:00"' in project()
    change("set-attribute", "Book.release", "=1965-08-01")

    status, book = post_book({"title": "Dune", "pages": 412})

    assert status == 200, book
    assert (book["joined"], book["opened"], book["at"]) == ("2024-01-31", "2024-01-31T00:00:00", "10:00:00")
    assert book["release"] == "1965-08-01"


def test_the_backend_applies_a_default_and_an_optional_attribute(project, change, post_book):
    change("batch", stdin="set-attribute Book.pages :int=7\nset-attribute Book.release :date?\n")

    status, book = post_book({"title": "Dune"})

    assert status == 200, book
    assert book["pages"] == 7 and book["release"] is None


def test_the_backend_enforces_a_new_type(project, change, post_book):
    assert post_book({**BOOK, "pages": "many"})[0] == 422
    change("set-attribute", "Book.pages", ":str")

    status, book = post_book({**BOOK, "pages": "many"})

    assert status == 200 and book["pages"] == "many"
    change("set-attribute", "Book.title", ":int")
    assert post_book(BOOK)[0] == 422


# Every way a hand-written file writes an attribute; a constraint navigates to one, an object model holds them,
# a method's code reads one, and a __main__ block uses an import.
HAND_WRITTEN = '''\
"""A shop, written by hand."""
import datetime

from besser.BUML.metamodel.object import ObjectModel
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, FloatType, IntegerType, Method, Multiplicity, Property,
    StringType,
)

# pages: a constructor over several lines
book_pages = Property(
    name="pages",
    type=IntegerType,  # how long it is
)
book_title = Property("title", StringType)  # positional
book_price = Property(name="price", type=FloatType)
book_price.is_optional = True  # set after the constructor
book = Class(name="Book", attributes={book_title, book_pages, book_price}, methods={
    Method(name="thick", code="def thick(self):\\n    return self.pages > 300\\n"),
})
shelf = Class(name="Shelf", attributes={Property(name="label", type=StringType)})
shelf_books = BinaryAssociation(
    name="shelf_books",
    ends={
        Property(name="shelf", type=shelf, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),  # the books on it
    },
)
long_enough = Constraint(name="long_enough", context=book, language="OCL",
                         expression="context Book inv long_enough: self.pages > 10")
shop = DomainModel(name="Shop", types={book, shelf}, associations={shelf_books}, constraints={long_enough})

# Objects
dune = book("dune").attributes(title="Dune", pages=412, price=9.5).build()
top = shelf("top").attributes(label="Top").build()
top.books = {dune}
shop_objects = ObjectModel(name="ShopObjects", objects={dune, top})

if __name__ == "__main__":
    print(datetime.date.today(), shop.name)
'''


@pytest.fixture
def hand_written(write, tmp_path):
    write("model.py", HAND_WRITTEN)
    return lambda: (tmp_path / "model.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("path, change_, summary, removed, added", [
    # The constraint holds and stays as written; the comment stays on its line.
    ("Book.pages", ":int?=20", "changed Book.pages from int to int?=20",
     [], ["    is_optional=True,", "    default_value=20,"]),
    ("Book.title", ":str?", "changed Book.title from str to str?",
     ['book_title = Property("title", StringType)  # positional'],
     ['book_title = Property("title", StringType, is_optional=True)  # positional']),
    ("Book.price", ":float", "changed Book.price from float? to float",
     ["book_price.is_optional = True  # set after the constructor"],
     ["book_price.is_optional = False  # set after the constructor"]),
])
def test_set_attribute_edits_a_hand_written_file_where_it_writes_the_attribute(
        besser, hand_written, change, path, change_, summary, removed, added):
    before = hand_written()

    assert change("set-attribute", path, change_) == f"model.py: {summary}"

    assert _changed_lines(before, hand_written()) == (removed, added)
    checked = besser("validate", "model.py", "--ocl")
    assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.parametrize("args, message", [
    (("Book.pages", ":str"), "constraint long_enough uses Book.pages as int and would not hold for str: change it "
                             "first, or remove it (besser model remove long_enough)"),
    (("Book.price", ":int"), "object dune (price=9.5) holds no int: change the value first"),
    # The object model takes no int for a float either.
    (("Book.pages", ":float"), "object dune (pages=412) holds no float: change the value first"),
    (("Book.pages", ":Shelf"), "'Shelf' is a class: an attribute cannot hold a class, an association links them: "
                               "besser model remove Book.pages, then besser model add-association book_pages "
                               "book:Book[*] pages:Shelf[1]"),
    (("Shelf.books", ":int"), "Shelf.books is an association end: besser model set-multiplicity Shelf.books [*]"),
    (("Book.pages", "count:int"), "'count:int' names another attribute: write :type, :type? or =default, the name "
                                  "stays (besser model rename Book.pages count renames it)"),
    (("Book.pages", "int"), "'int' changes nothing: write the parts to change as add-attribute writes them, "
                            "without the name: :type, :type? (optional), =default, = (no default); e.g. besser "
                            "model set-attribute Book.pages :int?=0"),
    (("Book.pages", ":int"), "Book.pages is int already"),
    (("Book.pages", "="), "Book.pages has no default to drop"),
    (("Book.pages", "=x"), "default 'x' is not an int"),
])
def test_set_attribute_refuses_what_it_would_break(hand_written, refused, args, message):
    assert message in refused("set-attribute", *args)


def test_a_kept_default_that_does_not_fit_the_new_type_is_refused_with_both_commands(project, change, refused):
    change("set-attribute", "Book.pages", "=12")
    assert change("set-attribute", "Book.pages", ":str") == "model.py: changed Book.pages from int=12 to str=12"
    change("set-attribute", "Book.pages", "=many")

    assert ("the default many of Book.pages does not fit int (default 'many' is not an int (a whole number, e.g. 0)): "
            "give one (besser model set-attribute Book.pages :int=VALUE) or drop it "
            "(besser model set-attribute Book.pages :int=)") in refused("set-attribute", "Book.pages", ":int")
    assert 'Property(name="pages", type=StringType, default_value="many")' in project()


def test_an_enumeration_type_and_its_literal_as_default(project, change, besser):
    change("set-enum", "Format", "PAPER", "EBOOK")

    assert change("set-attribute", "Book.title", ":Format=EBOOK") == ("model.py: changed Book.title from str to "
                                                                     "Format=EBOOK")
    assert 'Property(name="title", type=format, default_value="EBOOK")' in project()
    assert besser("validate", "model.py").returncode == 0


def test_an_attribute_defined_on_its_own_takes_a_new_enumeration_as_type(besser, change, tmp_path):
    """The GUI starter defines each attribute before its class: a new enumeration goes before them."""
    assert besser("init", "--kind", "gui").returncode == 0
    change("set-enum", "Genre", "NOVEL", "POEM")

    assert change("set-attribute", "Book.title", ":Genre=POEM") == "model.py: changed Book.title from str to Genre=POEM"
    text = (tmp_path / "model.py").read_text(encoding="utf-8")
    assert text.index("genre = Enumeration(") < text.index('book_title = Property(name="title", type=genre')
    assert besser("validate", "model.py").returncode == 0


def test_set_attribute_keeps_windows_line_endings(project, change, tmp_path):
    path = tmp_path / "model.py"
    path.write_bytes(project().replace("\n", "\r\n").encode())

    change("set-attribute", "Book.pages", ":float?")

    data = path.read_bytes()
    assert b'    Property(name="pages", type=FloatType, is_optional=True),\r\n' in data
    assert b"\n" not in data.replace(b"\r\n", b"")


# ── set-multiplicity ────────────────────────────────────────────────────────


def test_set_multiplicity_changes_the_bounds_only(project, change):
    before = project()

    by_association = change("set-multiplicity", "book_authors.authors", "[*]")
    by_class = change("set-multiplicity", "Book.library", "0..1")

    assert by_association == "model.py: changed Book.authors (book_authors) from [1..*] to [*]"
    assert by_class == "model.py: changed Book.library (library_books) from [1] to [0..1]"
    assert _changed_lines(before, project()) == (
        ['    Property(name="library", type=library, multiplicity=Multiplicity(1, 1)),',
         '    Property(name="authors", type=author, multiplicity=Multiplicity(1, "*")),'],
        ['    Property(name="library", type=library, multiplicity=Multiplicity(0, 1)),',
         '    Property(name="authors", type=author, multiplicity=Multiplicity(0, "*")),'])
    # The association keeps its place in the file: the lines around it are as they were.
    assert project().index("library_books = BinaryAssociation(") == before.index("library_books = BinaryAssociation(")


def test_the_backend_follows_a_required_or_optional_end(project, change, post_book):
    assert post_book({**BOOK, "library": None})[0] == 422  # [1]: a book needs its library

    change("batch", stdin="set-multiplicity Book.library [0..1]\nset-multiplicity book_authors.authors [*]\n")

    status, book = post_book({**BOOK, "library": None, "authors": []})
    assert status == 200, book
    assert book["library_id"] is None
    change("set-multiplicity", "Book.library", "[1]")
    assert post_book({**BOOK, "library": None})[0] == 422


def test_set_multiplicity_in_a_hand_written_file(hand_written, change, besser):
    before = hand_written()

    assert change("set-multiplicity", "Shelf.books", "[1..*]") == ("model.py: changed Shelf.books (shelf_books) "
                                                                  "from [*] to [1..*]")

    assert _changed_lines(before, hand_written()) == (
        ['        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),  # the books on it'],
        ['        Property(name="books", type=book, multiplicity=Multiplicity(1, "*")),  # the books on it'])
    assert besser("validate", "model.py", "--ocl").returncode == 0


@pytest.mark.parametrize("args, message", [
    # The object model links the shelf to one book: it would have too few.
    (("Shelf.books", "[2..*]"), "the object model would be invalid once Shelf.books is [2..*]: Object 'top' "
                                "violates multiplicity 2..* for association end 'books'"),
    (("Shelf.books", "[*]"), "Shelf.books is [*] already"),
    (("Book.pages", "[1]"), "'Book.pages' is not an association end: name one as Class.end or association.end"),
    (("Shelf.books", "[2..1]"), "'[2..1]': not a multiplicity"),
    (("Shelf.books", "many"), "'many' is not a multiplicity: write [1], [0..1], [*], [1..*] or [n..m]"),
])
def test_set_multiplicity_refuses_what_it_would_break(hand_written, refused, args, message):
    assert message in refused("set-multiplicity", *args)


def test_an_end_without_a_multiplicity_gets_one(write, change, tmp_path):
    write("model.py", '''\
        from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Property, StringType

        a = Class(name="A", attributes={Property(name="x", type=StringType)})
        b = Class(name="B", attributes={Property(name="y", type=StringType)})
        ab = BinaryAssociation(name="ab", ends={Property(name="a", type=a), Property(name="bs", type=b)})
        m = DomainModel(name="M", types={a, b}, associations={ab})
        ''')

    assert change("set-multiplicity", "ab.bs", "[*]") == "model.py: changed A.bs (ab) from [1] to [*]"
    text = (tmp_path / "model.py").read_text()
    # The line would grow past the limit: the new argument goes on a line of its own.
    assert 'Property(name="bs", type=b,\n' in text and ' multiplicity=Multiplicity(0, "*"))})\n' in text


# ── set-abstract, remove-parent ─────────────────────────────────────────────


def test_set_abstract_and_back(project, change, besser, post_book):
    before = project()

    run = besser("model", "batch", "-", stdin="add-class Work\nset-abstract Work true\n", output=None)

    assert run.returncode == 0, run.stderr
    assert run.stdout == "model.py: added class Work; made Work abstract\n"
    # No class specializes it: what validate warns of is said.
    assert ("warning: no concrete class specializes Work, so no Work object can exist: add one "
            "(besser model add-class NAME --parent Work)") in run.stderr
    assert 'work = Class(name="Work", is_abstract=True)' in project()
    change("add-parent", "Book", "Work")
    post_book(BOOK)
    assert change("set-abstract", "Work", "false") == "model.py: made Work concrete"
    assert 'work = Class(name="Work")' in project()
    change("remove-parent", "Book", "Work")
    change("remove", "Work")
    # What add-parent left: the empty set of generalizations (its import went with the last one).
    assert _changed_lines(before, project()) == ([], ["    generalizations=set(),"])


@pytest.mark.parametrize("args, message", [
    (("Book", "true"), "object dune (shop_objects) is a Book: an abstract class has no objects; make each an object "
                       "of a subclass first"),
    (("Book", "false"), "Book is concrete already"),
])
def test_set_abstract_refusals(hand_written, refused, args, message):
    assert message in refused("set-abstract", *args)


# A hand-written file with a parent: Book specializes Work by a variable, Author specializes Person in the set.
WITH_PARENTS = '''\
from besser.BUML.metamodel.structural import (
    Class, Constraint, DomainModel, Generalization, Property, StringType,
)

work = Class(name="Work", attributes={Property(name="code", type=StringType)})
book = Class(name="Book", attributes={Property(name="title", type=StringType)})
person = Class(name="Person", attributes={Property(name="name", type=StringType)})
author = Class(name="Author", attributes={Property(name="email", type=StringType)})
book_is_work = Generalization(general=work, specific=book)  # a book is a work
coded = Constraint(name="coded", context=book, language="OCL", expression="context Book inv coded: self.code <> ''")
model = DomainModel(
    name="Library",
    types={work, book, person, author},
    generalizations={book_is_work, Generalization(general=person, specific=author)},
    constraints={coded},
)
'''


def test_remove_parent_keeps_the_class(write, change, refused, besser, tmp_path):
    write("model.py", WITH_PARENTS)

    assert change("remove-parent", "Author", "Person") == "model.py: Author is no longer a Person and no longer has name"
    after = (tmp_path / "model.py").read_text()
    assert _changed_lines(WITH_PARENTS, after) == (
        ["    generalizations={book_is_work, Generalization(general=person, specific=author)},"],
        ["    generalizations={book_is_work},"])
    assert ("constraint coded would no longer hold against the model once Book is no Work: change it first, or "
            "remove it (besser model remove coded)") in refused("remove-parent", "Book", "Work")
    assert "Author is no direct Person (its parents: none)" in refused("remove-parent", "Author", "Person")
    change("remove", "coded")
    assert change("remove-parent", "Book", "Work") == "model.py: Book is no longer a Work and no longer has code"
    text = (tmp_path / "model.py").read_text()
    assert "book_is_work" not in text and "    generalizations=set(),\n" in text
    assert besser("info", "model.py", "--class", "Book", "--json").json["classes"][0]["parents"] == []


def test_remove_parent_refuses_an_object_that_holds_what_was_inherited(write, refused):
    write("model.py", WITH_PARENTS + 'from besser.BUML.metamodel.object import ObjectModel\n'
                                     'emma = book("emma").attributes(title="Emma", code="E1").build()\n'
                                     'objects = ObjectModel(name="Objects", objects={emma})\n')

    assert ("object emma (code) holds a value of an attribute Book has from Work: change the objects first"
            in refused("remove-parent", "Book", "Work"))


# ── an enumeration literal in OCL text ──────────────────────────────────────

STATUS = """\
set-enum Status Open Done
add-attribute Book status:Status=Open
add-attribute Author status:str?
add-constraint Book "self.status <> 'Done'" --name not_done
add-constraint Author "self.status <> 'Done'" --name author_text
add-constraint Library "self.books->forAll(b | b.status <> 'Done')" --name all_open
"""


def test_rename_a_literal_renames_its_quoted_name_where_it_is_compared(project, change, besser):
    change("batch", stdin=STATUS)
    before = project()

    run = besser("model", "rename", "Status.Done", "Finished", output=None)

    # Before: the constraint kept 'Done', which no status is any longer: it held for every book.
    assert run.returncode == 0, run.stderr
    # all_open: b is a Book, which the parser knows, though an Author has a status too.
    assert run.stdout == ("model.py: renamed Status.Done to Status.Finished; constraint all_open, not_done: "
                          "'Done' -> 'Finished'\n")
    assert run.stderr == ""
    removed, added = _changed_lines(before, project())
    for name in ("not_done", "all_open"):
        assert [line for line in added if name in line] == [line.replace("<> 'Done'", "<> 'Finished'")
                                                            for line in removed if name in line]
    assert "self.status <> 'Done'\", language=\"OCL\")" in project()  # Author's status is text
    assert besser("validate", "model.py", "--ocl").returncode == 0


def test_rename_a_literal_leaves_the_same_text_where_it_is_compared_to_something_else(project, change, besser):
    change("batch", stdin=STATUS + """\
set-enum Stage Done Draft
add-attribute Library stage:Stage=Draft
add-constraint Library "self.stage <> 'Done' and self.books->forAll(b | b.status <> 'Done')" --name both
add-constraint Library "self.books->forAll(b | b.status <> 'Done' and b.title.concat('') <> 'Done')" --name title
""")

    run = besser("model", "rename", "Status.Done", "Finished", output=None)

    assert run.returncode == 0, run.stderr
    assert "self.stage <> 'Done' and self.books->forAll(b | b.status <> 'Finished')" in project()
    assert "b.status <> 'Finished' and b.title.concat('') <> 'Done'" in project()
    # The rename is made where it is known, and the warning names only the constraint with a text left to check.
    assert run.stderr == ("warning: constraint title holds 'Done' where it may not mean Status.Done: check it says "
                          "'Finished' where it should\n")


@pytest.mark.parametrize("args", [("remove", "Status.Done"), ("set-enum", "Status", "Open")])
def test_a_literal_a_constraint_compares_to_is_not_removed(project, change, refused, args):
    change("batch", stdin=STATUS)

    assert ("constraint all_open, not_done compares to Status.Done: change it first, or remove it "
            "(besser model remove all_open)") in refused(*args)


# The GUI starter, with Book a Work whose code its table shows.
def _gui_with_parent(text: str) -> str:
    text = text.replace('book_title = Property(name="title", type=StringType)\n',
                        'work_code = Property(name="code", type=StringType)\n'
                        'work = Class(name="Work", attributes={work_code})\n'
                        'book_title = Property(name="title", type=StringType)\n')
    text = text.replace('types={book, author}, associations={book_authors})',
                        'types={work, book, author}, associations={book_authors},\n'
                        '                             generalizations={Generalization(general=work, specific=book)})')
    text = text.replace('    FieldColumn(label="Pages", field=book_pages),\n',
                        '    FieldColumn(label="Pages", field=book_pages),\n'
                        '    FieldColumn(label="Code", field=work_code),\n')
    return text.replace("    Class,\n", "    Class,\n    Generalization,\n")


def test_the_gui_tables_follow_each_in_place_change(besser, change, tmp_path):
    assert besser("init", "--kind", "gui").returncode == 0
    path = tmp_path / "model.py"
    path.write_text(_gui_with_parent(path.read_text()), encoding="utf-8")
    assert besser("validate", "model.py").returncode == 0

    line = change("batch", stdin=(
        "set-attribute Book.pages :float?=0\n"
        "set-multiplicity book_authors.authors [*]\n"
        "set-abstract Work true\n"
        "remove-parent Book Work\n"))

    assert line == ("model.py: changed Book.pages from int to float?=0; changed Book.authors (book_authors) from "
                    "[1..*] to [*]; made Work abstract; Book is no longer a Work and no longer has code; its columns of Work from table "
                    "book_table")
    text = path.read_text()
    # The column of the retyped attribute stays; the one of what Book no longer inherits goes.
    assert '    FieldColumn(label="Pages", field=book_pages),\n])' in text and "field=work_code" not in text
    assert besser("validate", "model.py", "--ocl").returncode == 0
    generated = besser("generate", "web_app", "model.py", "-o", "out")
    assert generated.returncode == 0, generated.stdout + generated.stderr
    page = (tmp_path / "out" / "frontend" / "src" / "pages" / "Books.tsx").read_text(encoding="utf-8")
    assert '"label": "Pages"' in page and '"label": "Code"' not in page


def test_a_batch_mixes_in_place_changes_and_renames(project, change, besser):
    line = change("batch", stdin=(
        "set-attribute Book.pages :int?=1\n"
        "rename Book.pages length\n"
        "set-multiplicity Library.books [1..*]\n"
        "rename library_books.books volumes\n"
        "set-attribute Book.length =\n"))

    assert line == ("model.py: changed Book.pages from int to int?=1; renamed Book.pages to Book.length; "
                    "changed Library.books (library_books) from [*] to [1..*]; renamed library_books.books to "
                    "library_books.volumes; changed Book.length from int?=1 to int?")
    info = besser("info", "model.py").stdout
    assert "length:int?" in info and "volumes:Book[1..*]" in info
    assert besser("validate", "model.py", "--ocl").returncode == 0


# ── the imports a change adds or leaves unused ──────────────────────────────


def _imports(text: str) -> str:
    return text[text.index("from besser.BUML.metamodel.structural import"):text.index("\n)\n") + 3]


def test_a_new_name_goes_in_order_into_a_sorted_import(project, change):
    before = project()

    change("add-attribute", "Book", "due:datetime", "opened:time")

    # Before: DateTimeType and TimeType were appended after StringType.
    assert _imports(project()) == (
        "from besser.BUML.metamodel.structural import (\n    BinaryAssociation,\n    Class,\n    DateTimeType,\n"
        "    DateType,\n    DomainModel,\n    IntegerType,\n    Multiplicity,\n    Property,\n    StringType,\n"
        "    TimeType,\n)\n")
    assert _changed_lines(before, project())[0] == []


ONE_LINE_IMPORT = '''\
from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Property, StringType

a = Class(name="A", attributes={Property(name="x", type=StringType)})
b = Class(name="B", attributes={Property(name="y", type=StringType)})
ab = BinaryAssociation(name="ab", ends={Property(name="a", type=a), Property(name="bs", type=b)})
m = DomainModel(name="M", types={a, b}, associations={ab})
'''


def test_an_import_on_one_line_stays_in_order_and_is_wrapped_past_the_line_limit(write, change, tmp_path):
    write("model.py", ONE_LINE_IMPORT)

    change("set-multiplicity", "ab.bs", "[*]")
    one_line = (tmp_path / "model.py").read_text()
    change("add-attribute", "A", "n:int")

    assert one_line.startswith("from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, "
                               "Multiplicity, Property, StringType\n\n")
    # Before: 'IntegerType' was appended, a line of 130 characters.
    assert (tmp_path / "model.py").read_text().startswith(
        "from besser.BUML.metamodel.structural import (\n    BinaryAssociation,\n    Class,\n    DomainModel,\n"
        "    IntegerType,\n    Multiplicity,\n    Property,\n    StringType,\n)\n\n")


def test_an_import_a_change_leaves_unused_goes(project, change):
    before = project()

    change("set-attribute", "Book.pages", ":float")
    change("set-attribute", "Book.pages", ":int")
    assert project() == before  # FloatType came and went
    change("remove", "Book.release")

    # Before: DateType stayed imported, used by nothing.
    assert _changed_lines(before, project()) == (["    DateType,", '    Property(name="release", type=DateType),'], [])


def test_an_import_used_elsewhere_stays(write, change, tmp_path):
    # IntegerType: in a __main__ block; DateType: by another model of the file; Method: by no one before.
    write("model.py", '''\
        from besser.BUML.metamodel.structural import Class, DateType, DomainModel, IntegerType, Method, Property

        book = Class(name="Book", attributes={Property(name="pages", type=IntegerType),
                                              Property(name="due", type=DateType)})
        shelf = Class(name="Shelf", attributes={Property(name="since", type=DateType)})
        library = DomainModel(name="Library", types={book})
        storage = DomainModel(name="Storage", types={shelf})

        if __name__ == "__main__":
            print(IntegerType)
        ''')
    before = (tmp_path / "model.py").read_text()

    change("--use", "library", "batch", stdin="remove Book.pages\nremove Book.due\n")

    assert _changed_lines(before, (tmp_path / "model.py").read_text()) == (
        ['book = Class(name="Book", attributes={Property(name="pages", type=IntegerType),',
         '                                      Property(name="due", type=DateType)})'],
        ['book = Class(name="Book", attributes=set())'])


def test_a_parent_class_the_cli_wrote_is_removed_with_its_generalizations(project, change, besser):
    # The generalizations are written as add-class --parent and add-parent write them: inline, unnamed.
    change("batch", stdin="add-class Person nickname:str\nadd-class Student --parent Person\nadd-parent Book Person\n")
    assert "generalizations={Generalization(general=person, specific=student)" in project()

    # Before: refused, "cannot find where 'Generalization(...)' is written ...; edit it by hand".
    assert change("remove", "Person") == "model.py: removed Person"

    text = project()
    assert "person" not in text and "Generalization" not in text and "    generalizations=set(),\n" in text
    assert besser("info", "model.py", "--class", "Book", "--json").json["classes"][0]["parents"] == []


def test_remove_parent_drops_the_inherited_columns_add_screen_and_add_parent_wrote(besser, change, tmp_path):
    assert besser("init", "--kind", "gui").returncode == 0
    change("batch", stdin="add-class Work code:str\nadd-parent Book Work\nadd-class Novel genre:str --parent Book "
                          "--screen\n")
    assert (tmp_path / "model.py").read_text().count("field=work_code") == 2  # Books and Novels show the code

    line = change("remove-parent", "Book", "Work")

    assert line == ("model.py: Book is no longer a Work and no longer has code; its columns of Work from table "
                    "book_table, novel_table")
    assert "field=work_code" not in (tmp_path / "model.py").read_text()
    assert besser("validate", "model.py", "--ocl").returncode == 0
    assert besser("generate", "web_app", "model.py", "-o", "out").returncode == 0


def test_remove_parent_takes_the_cards_and_charts_that_show_what_was_inherited(besser, change, tmp_path):
    """Before: they stayed, on an attribute the class no longer has, and nothing said so; nor did a column that
    follows an end to the class, or method code."""
    assert besser("init", "--kind", "gui").returncode == 0
    change("batch", stdin="add-class Work code:str price:float\nadd-parent Book Work\nadd-class Shelf row:int --screen\n"
                          "add-association shelf_book shelves:Shelf[*] first:Book[0..1]\nadd-column Shelf first.code\n"
                          "add-association work_shelf works:Work[*] place:Shelf[0..1]\n"
                          "add-page Stats\nadd-card Stats Total sum:Book.price\n"
                          "add-card Stats Cheap count:Book --where 'price < 3'\nadd-chart Stats Codes count:Book --by code\n"
                          "add-card Stats Works sum:Work.price\nadd-card Stats Pages sum:Book.pages\n")
    change("add-method", "Book", "tag() -> str", "--code", "def tag(self):\n    return self.code")

    result = besser("model", "remove-parent", "Book", "Work", output=None)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == (
        "model.py: Book is no longer a Work and no longer has code, price, place; its columns of Work from table "
        "book_table, shelf_table; and chart 'Codes', card 'Cheap', card 'Total' of screen Stats")
    assert "the code of method Book.tag still uses code" in result.stderr
    info = besser("info", "model.py").stdout
    assert "card 'Works'" in info and "card 'Pages'" in info and "'Cheap'" not in info
    assert besser("validate", "model.py").returncode == 0
    assert besser("generate", "web_app", "model.py", "-o", "out").returncode == 0


def test_an_attribute_the_filter_of_a_table_names_is_not_removed(besser, change, refused, tmp_path):
    assert besser("init", "--kind", "gui").returncode == 0
    change("batch", stdin="add-class Work code:str\nadd-parent Book Work\n")
    path = tmp_path / "model.py"
    text = path.read_text(encoding="utf-8")
    bound = "book_table.data_binding = DataBinding(domain_concept=book)"
    assert bound in text
    path.write_text(text.replace(bound, bound[:-1] + ", filter_expression=\"code == 'A'\")"), encoding="utf-8")

    for arguments in (("remove", "Work.code"), ("remove-parent", "Book", "Work")):
        assert "the filter of table book_table of screen Books has a condition on code: remove the page first " \
            in refused(*arguments)
    # The commands it names clear the way.
    assert "(besser model remove-page Books, then add-screen Book for one without it)" in refused("remove", "Work.code")
    change("batch", stdin="remove-page Books\nadd-screen Book\nremove Work.code\n")


def test_a_rename_into_another_class_names_the_commands_that_move_an_attribute(project, change, refused):
    """Before: "'Book.email' is not a name (letters, digits, _)", which does not say how to move it."""
    change("set-attribute", "Author.email", ":str(80)?")
    assert ("'Book.email' is not a name: rename keeps an attribute in its class. To move it: besser model remove "
            "Author.email, then besser model add-attribute Book \"email:str(80)?\" (the values stored in Author.email "
            "are lost)") in refused("rename", "Author.email", "Book.email")
    assert "write the new name alone, besser model rename Author.email mail" in refused(
        "rename", "Author.email", "Author.mail")
    assert "to move it, remove it and add it to Book" in refused("rename", "Author.books", "Book.books")


def test_a_unique_attribute_is_marked_shown_and_changed_in_place(project, change, refused, besser):
    """``Property.is_external_id``: the generators write a unique column for it, and no command set it."""
    assert change("add-attribute", "Author", "code:str", "--unique") == "model.py: added Author.code:str (unique)"
    assert "Author.code is unique already" in refused("set-attribute", "Author.code", "--unique")
    # Two of a class are its key together: marking the second makes the first one repeatable, so the line says it.
    assert change("set-attribute", "Author.name", "--unique") == (
        "model.py: changed Author.name from str to str (unique); Author: code, name are unique together, not each "
        "alone (for one alone: add-constraint Author \"Author.allInstances()->isUnique(code)\")")
    assert "class Author: name:str (unique with code), email:str, code:str (unique with name)" in besser(
        "info", "model.py").stdout
    held = json.loads(besser("info", "model.py", "--json").stdout)["models"][0]["classes"]
    author = next(cls for cls in held if cls["name"] == "Author")
    assert {a["name"]: a.get("unique") for a in author["attributes"]} == {
        "name": ["code", "name"], "email": None, "code": ["code", "name"]}
    assert change("remove", "Author.code").endswith("removed Author.code; Author.name is unique on its own now")
    assert change("set-attribute", "Author.name", "--no-unique").endswith("changed Author.name from str (unique) to str")
    assert "is_external_id" not in project()


def test_add_class_takes_the_names_of_its_unique_attributes(project, change, refused):
    assert change("add-class", "Room", "building:str", "number:int", "floor:int", "--unique", "building", "number") == (
        "model.py: added class Room with 3 attributes (building, number unique together)")
    assert project().count("is_external_id=True") == 2
    assert "--unique names label, which Tag is not given" in refused("add-class", "Tag", "name:str", "--unique", "label")


@pytest.mark.parametrize("command", [
    ("add-class", "Tag", "code:str?", "--unique", "code"),
    ("add-attribute", "Author", "code:str?", "--unique"),
    ("set-attribute", "Author.name", ":str?", "--unique"),
    ("set-attribute", "Author.email", ":str?"),
])
def test_an_optional_attribute_is_not_made_unique(project, change, refused, command):
    """The metamodel refuses it, with a message about 'an external identifier'."""
    change("set-attribute", "Author.email", "--unique")
    said = refused(*command)
    assert "is optional, and part of the class's key is required: leave out '?'" in said
    assert ".allInstances()->isUnique(" in said


def test_a_generated_backend_refuses_a_duplicate_with_a_message(project, change, besser, write, tmp_path):
    config = (tmp_path / "besser.toml").read_text(encoding="utf-8")
    assert 'extra_routes = "none"' in config
    write("besser.toml", config.replace('"none"', '["bulk"]'))  # a bulk create refuses it too
    change("set-attribute", "Author.email", "--unique")
    change("add-class", "Room", "building:str", "number:int", "--unique", "building", "number")
    change("add-attribute", "Library", "code:str?")
    # An optional attribute is unique where it is given.
    assert change("add-constraint", "Library", "Library.allInstances()->isUnique(code)").endswith(
        "; a generated backend enforces it with a unique column (409 on a duplicate)")
    write("tests/test_duplicates.py", textwrap.dedent("""\
        import pytest

        A = {"name": "A", "email": "a@x.org"}
        B = {"name": "B", "email": "b@x.org"}


        @pytest.mark.parametrize("path, first, second, duplicate", [
            ("/author/", A, B, {"name": "C", "email": "a@x.org"}),
            ("/room/", {"building": "X", "number": 1}, {"building": "X", "number": 2}, {"building": "X", "number": 1}),
        ])
        def test_a_duplicate_is_refused(client, path, first, second, duplicate):
            assert client.post(path, json=first).status_code == 200
            assert client.post(path, json=second).status_code == 200
            created = client.post(path, json=duplicate)
            assert created.status_code == 409 and "already exists" in created.text, created.text
            assert client.put(f"{path}2/", json=duplicate).status_code == 409
            assert client.put(f"{path}1/", json=first).status_code == 200
            bulk = client.post(f"{path}bulk/", json=[duplicate])
            assert bulk.status_code == 400 and "already exists" in bulk.text, bulk.text
            assert len(client.get(path).json()) == 2


        def test_an_optional_one_is_unique_where_it_is_given(client):
            codes = [client.post("/library/", json={"name": "L", "address": "x", **code}).status_code
                     for code in ({}, {}, {"code": "1"}, {"code": "1"})]
            assert codes == [200, 200, 200, 409]
        """))
    applied = besser("apply")
    assert applied.returncode == 0, applied.stdout + applied.stderr


def test_a_class_with_the_only_association_of_the_model_is_removed(tmp_path, besser):
    """The association goes, written in the model's set, and its own set of ends with it: two edits of one text."""
    (tmp_path / "one.py").write_text(textwrap.dedent("""\
        from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Multiplicity, Property

        Visit = Class(name="Visit")
        Doctor = Class(name="Doctor")
        clinic = DomainModel(name="Clinic", types={Visit, Doctor}, associations={BinaryAssociation(name="done_by", ends={
            Property(name="visits", type=Visit, multiplicity=Multiplicity(0, "*")),
            Property(name="doctor", type=Doctor, multiplicity=Multiplicity(1, 1)),
        })})
        """), encoding="utf-8")
    run = besser("model", "remove", "Doctor", "--file", "one.py")
    assert run.returncode == 0 and "removed Doctor and association done_by" in run.stdout, run.stdout + run.stderr
    assert 'types={Visit}, associations=set())' in (tmp_path / "one.py").read_text(encoding="utf-8")


# ── association classes ─────────────────────────────────────────────────────


@pytest.fixture
def enrolled(project, change):
    """The starter with Student, Course and the association class Enrollment between them."""
    change("add-class", "Student", "name:str")
    change("add-class", "Course", "title:str")
    assert change("add-association-class", "Enrollment", "students:Student[*]", "courses:Course[*]", "grade:int?") == (
        "model.py: added association class Enrollment with 1 attribute "
        "(association enrollment: students:Student[*] courses:Course[*])")
    return project


def test_an_association_class_is_shown_and_edited_like_a_class(enrolled, change, refused, besser):
    info = besser("info", "model.py").stdout
    assert "    association class Enrollment: grade:int?\n" in info
    assert "    association enrollment: students:Student[*] courses:Course[*]\n" in info
    assert "association class Enrollment\n  association enrollment: courses:Course[*] students:Student[*]\n" in besser(
        "info", "model.py", "--class", "Enrollment").stdout
    classes = json.loads(besser("info", "model.py", "--json").stdout)["models"][0]["classes"]
    assert {cls["name"]: cls["association"] for cls in classes if "association" in cls} == {"Enrollment": "enrollment"}
    assert "has a type named 'Enrollment' already" in refused(
        "add-association-class", "Enrollment", "a:Student[*]", "b:Course[*]")
    assert "Course has a member named 'students' already" in refused(
        "add-association-class", "Grade", "students:Student[*]", "b:Course[*]")

    change("add-attribute", "Enrollment", "since:date")
    change("set-multiplicity", "enrollment.courses", "[1..*]")
    # Its association is named after it, and so follows its rename.
    assert "; association enrollment -> registration" in change("rename", "Enrollment", "Registration")
    assert "enrollment" not in enrolled().lower().replace('.renames = [("enrollment", "registration")]', "")
    change("remove", "Registration.grade")
    change("remove", "Registration.since")
    assert "AssociationClass(name=\"Registration\", attributes=set(), association=registration_link)" in enrolled()
    # Without attributes from the start, which the constructor requires.
    change("add-association-class", "Teaching", "teachers:Author[*]", "taught:Course[*]")
    assert besser("validate", "model.py", "--ocl").returncode == 0


def test_an_association_class_from_a_class_to_itself_is_refused(enrolled, refused, change, besser):
    """Every route of its generated backend answered 500. The commands of the refusal give one that works."""
    said = refused("add-association-class", "Mentoring", "mentor:Student[*]", "mentee:Student[*]")
    assert "Mentoring would link Student to itself, which a generated backend cannot serve" in said
    change("add-class", "Mentoring")
    for end in ("mentor", "mentee"):
        assert (f'add-association mentoring_{end} "mentorings_{end}:Mentoring[*]" "{end}:Student[1]"') in said
        change("add-association", f"mentoring_{end}", f"mentorings_{end}:Mentoring[*]", f"{end}:Student[1]")
    applied = besser("apply")
    assert applied.returncode == 0, applied.stdout + applied.stderr


def test_the_link_body_info_shows_is_the_one_the_backend_takes(enrolled, besser, write):
    line = '  backend links: {}: [{{"target": <{} id>, "grade": ...}}]'
    of_class = {name: besser("info", "model.py", "--class", name).stdout for name in ("Student", "Enrollment", "Author")}
    assert line.format('Student body: "courses"', "Course") in of_class["Student"]
    assert "Course body" not in of_class["Student"] and "Course body" in of_class["Enrollment"]
    assert "listens to sql_alchemy.Enrollment (courses_id, students_id)" in of_class["Student"]
    assert "backend links" not in of_class["Author"]


def test_a_chart_out_of_an_association_class_says_what_to_do(enrolled, refused):
    assert ("'courses.title' leads out of the association class Enrollment, which pages do not follow: give Enrollment "
            "an attribute of its own") in refused("add-chart", "Overview", "Grades", "count:Enrollment",
                                                  "--by", "courses.title")


@pytest.mark.parametrize("removed, line", [
    ("Enrollment", "removed Enrollment and association enrollment, constraint enrollment_rule_1"),
    ("enrollment", "removed enrollment and association class Enrollment, constraint enrollment_rule_1"),
    ("Student.courses", "removed enrollment and association class Enrollment, constraint enrollment_rule_1"),
    ("Student", "removed Student and association enrollment, association class Enrollment, "
                "constraint enrollment_rule_1"),
])
def test_an_association_class_goes_with_its_association(enrolled, change, besser, removed, line):
    """One without the other is no model: the class needs its association, and the ends their classes."""
    change("add-constraint", "Enrollment", "self.grade >= 0")
    assert change("remove", removed) == f"model.py: {line}"
    assert "enrollment" not in enrolled().lower() and "AssociationClass" not in enrolled()
    assert besser("validate", "model.py", "--ocl").returncode == 0


def test_the_backend_holds_one_object_of_an_association_class_per_pair(enrolled, besser, write):
    write("tests/test_enrollment.py", textwrap.dedent("""\
        def test_one_enrollment_per_pair(client):
            assert client.post("/student/", json={"name": "Ann"}).status_code == 200
            assert client.post("/course/", json={"title": "Math"}).status_code == 200
            link = {"students": 1, "courses": 1, "grade": 3}
            assert client.post("/enrollment/", json=link).status_code == 200
            assert client.post("/enrollment/", json=link).status_code == 409
            assert client.put("/enrollment/1/1/", json={**link, "grade": 5}).json()["grade"] == 5
        """))
    applied = besser("apply")
    assert applied.returncode == 0, applied.stdout + applied.stderr
