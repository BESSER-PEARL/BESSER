"""``besser model``: which file it changes when ``besser.toml`` has a mistake, what it says of the objects of the
classes it changes, and the answer to a name no element can have."""

import pytest

from tests.cli.conftest import LIBRARY_MODEL

OUTPUT = '[output.api]\ngenerator = "backend"\ndir = "api"\n'


@pytest.fixture
def two_models(write):
    write("model.py", LIBRARY_MODEL)
    write("shop.py", LIBRARY_MODEL)


@pytest.mark.parametrize("config, mistake", [
    ('model = "shop.py"\ntest_timeout = "600"\n', "test_timeout must be a positive number of seconds"),
    ('model = "shop.py"\ntests = "pytest"\n', "unknown key tests"),
    ('model = "shop.py\n', "not a TOML file"),
    ('model = "shop.py"\n' + OUTPUT.replace("dir", "folder"), "[output.api]: unknown key folder"),
])
def test_a_mistake_in_besser_toml_changes_no_file(besser, write, tmp_path, two_models, config, mistake):
    """It changed model.py, which besser.toml does not name, and exited 0."""
    write("besser.toml", config)

    run = besser("model", "add-class", "Tag", "label:str", "--json")

    assert run.returncode == 2 and run.json["changes"] == [] and run.json["files"] == []
    assert run.json["errors"][0].startswith("besser.toml: ") and mistake in run.json["errors"][0]
    assert "-f FILE" in run.json["errors"][0]
    assert [(tmp_path / name).read_text() for name in ("model.py", "shop.py")] == [LIBRARY_MODEL] * 2


@pytest.mark.parametrize("config, changed", [
    (None, "model.py"),
    ("", "model.py"),
    ('model = "shop.py"\n', "shop.py"),
    ('model = "shop.py"\n' + OUTPUT, "shop.py"),
])
def test_without_a_mistake_the_model_of_the_project_changes(besser, write, tmp_path, two_models, config, changed):
    if config is not None:
        write("besser.toml", config)

    run = besser("model", "add-class", "Tag", "label:str")

    assert run.returncode == 0 and run.stdout == f"{changed}: added class Tag with 1 attribute\n"
    assert [name for name in ("model.py", "shop.py") if "Tag" in (tmp_path / name).read_text()] == [changed]


def test_a_file_named_on_the_command_line_changes_whatever_besser_toml_holds(besser, write, tmp_path, two_models):
    write("besser.toml", 'model = "model.py"\ntest_timeout = "600"\n')

    assert besser("model", "-f", "shop.py", "add-class", "Tag", "label:str").returncode == 0
    assert "Tag" in (tmp_path / "shop.py").read_text()


@pytest.fixture
def with_objects(besser, tmp_path):
    """The starter with two books and a library, and a shelf without books."""
    assert besser("new", "model.py", "--kind", "object").returncode == 0
    assert besser("model", "add-class", "Shelf", "code:str").returncode == 0
    assert besser("model", "add-element", "Shelf", "s1", "code=A1").returncode == 0


def test_a_link_the_objects_lack_since_the_change_is_a_warning(besser, with_objects):
    """The file was left with an invalid object model, and the answer did not say so."""
    run = besser("model", "add-association", "book_shelf", "books:Book[*]", "shelf:Shelf[1]", "--json")

    [warning] = run.json["warnings"]
    assert run.returncode == 0 and run.json["changes"]
    assert warning.startswith("the objects of library_objects now lack a link this change requires")
    assert [line.split(" violates")[0].strip() for line in warning.splitlines()[1:]] == ["Object 'dune'", "Object 'emma'"]
    assert "association end 'shelf' of association 'book_shelf'" in warning
    # A later change of the classes is not what the objects lack the link since.
    assert besser("model", "add-attribute", "Shelf", "width:int", "--json").json["warnings"] == []
    # What the warning names adds the link.
    for book in ("dune", "emma"):
        assert besser("model", "connect", book, "s1", "--as", "shelf").returncode == 0
    assert besser("validate", "model.py").returncode == 0


def test_a_link_of_a_new_parent_is_named_too_and_a_long_list_is_cut(besser, with_objects):
    for number in range(5):
        assert besser("model", "batch", "-", stdin=f"add-element Book b{number} title=t pages=3\n"
                                                   f"connect city_library b{number} --as books\n").returncode == 0
    for change in (("add-class", "Item", "code:str"), ("add-association", "at", "items:Item[*]", "place:Shelf[1]")):
        assert besser("model", *change, "--json").json["warnings"] == []

    [warning] = besser("model", "add-parent", "Book", "Item", "--json").json["warnings"]

    assert warning.count("association end 'place'") == 5 and warning.endswith("\n  and 2 more")


@pytest.mark.parametrize("change", [
    ("add-association", "book_shelf", "books:Book[*]", "shelf:Shelf[0..1]"),
    ("add-attribute", "Book", "isbn:str"),
])
def test_a_change_the_objects_fit_warns_of_nothing(besser, with_objects, change):
    run = besser("model", *change, "--json")

    assert run.returncode == 0 and run.json["warnings"] == []


@pytest.mark.parametrize("change", [
    ("add-class", "Order Line", "qty:int"),
    ("add-class", "Order-Line"),
    ("add-class", ""),
    ("add-association", "book links", "b:Book[1]", "l:Library[*]"),
    ("set-enum", "Book Kind", "novel"),
    ("add-constraint", "Book", "self.pages > 0", "--name", "has pages"),
])
def test_a_name_no_element_can_have_is_a_bad_argument(besser, write, tmp_path, change):
    """The answer was exit 1 and "make it by hand", where the same name is refused."""
    write("model.py", LIBRARY_MODEL)

    run = besser("model", *change, output=None)

    assert run.returncode == 2 and "by hand" not in run.stderr
    assert "Name cannot" in run.stderr or "Hyphens are not allowed" in run.stderr
    assert (tmp_path / "model.py").read_text() == LIBRARY_MODEL


def test_a_rename_is_not_why_the_objects_lack_a_link(besser, with_objects):
    """The errors of before, with the new name in them, were taken for new ones."""
    assert besser("model", "add-association", "book_shelf", "books:Book[*]", "shelf:Shelf[1]").returncode == 0
    for old, new in (("Book.shelf", "location"), ("book_shelf", "stored_at"), ("Shelf", "Rack")):
        assert besser("model", "rename", old, new, "--json").json["warnings"] == []


@pytest.mark.parametrize("lines, named", [
    (["rename Book.shelf place", "add-association book_owner owned:Book[*] owner:Author[1]"], "owner"),
    (["add-association book_owner owned:Book[*] owner:Author[1]", "rename Book.owner holder"], "holder"),
])
def test_a_rename_beside_a_change_that_requires_a_link(besser, with_objects, write, lines, named):
    besser("model", "add-class", "Author", "name:str")
    assert besser("model", "add-association", "book_shelf", "books:Book[*]", "shelf:Shelf[1]").returncode == 0
    write("changes.txt", "\n".join(lines) + "\n")

    [warning] = besser("model", "batch", "changes.txt", "--json").json["warnings"]

    assert f"association end '{named}'" in warning and "'shelf'" not in warning and "'place'" not in warning


def test_an_object_value_with_more_digits_than_its_attribute_is_refused(besser, with_objects, tmp_path):
    assert besser("model", "add-attribute", "Book", "price:float(5,2)?").returncode == 0
    before = (tmp_path / "model.py").read_text()
    for value in ("12345.6", "2.345"):
        run = besser("model", "set-element", "dune", f"price={value}")
        assert run.returncode == 2 and f"price: {value} has too many digits" in run.stderr
    assert (tmp_path / "model.py").read_text() == before
    assert besser("model", "set-element", "dune", "price=19.99").returncode == 0
    narrower = besser("model", "set-attribute", "Book.price", ":float(3,2)?")
    assert narrower.returncode == 2 and "dune.price: 19.99 has too many digits" in narrower.stderr
