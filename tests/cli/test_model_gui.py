"""``besser model`` on a file that holds a GUI model too: ``add-screen``, and tables that follow their class.

Each change is checked where it shows: the file loads and validates, and the React pages the ``web_app``
generator writes from it hold the new page or column, and no longer the removed one.
"""

import json
import os
import re

import pytest

# A GUI model written by hand, unlike the starter: the domain model after the GUI model, screens written
# inside two modules (no variable), two tables bound to one class, one of them with a title of its own.
HAND_WRITTEN = '''\
from besser.BUML.metamodel.gui import DataBinding, FieldColumn, GUIModel, Module, Screen, Table
from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType

customer_name = Property(name="name", type=StringType)
customer_age = Property(name="age", type=IntegerType)
customer = Class(name="Customer", attributes={customer_name, customer_age})

recent = Table(name="recent", title="Recent customers", data_binding=DataBinding(domain_concept=customer),
               columns=[FieldColumn(label="Who", field=customer_name)])
everyone = Table(name="everyone", title="Customers", action_buttons=True, data_binding=DataBinding(
    domain_concept=customer), columns=[
    FieldColumn(label="Name", field=customer_name),
    FieldColumn(label="Age", field=customer_age),
])

admin = Module(name="admin", screens={Screen(name="Customers", description="Customers", view_elements={everyone})})
shop_gui = GUIModel(name="ShopApp", package="shop", versionCode="1", versionName="1.0", description="A shop", modules={
    Module(name="home", screens={
        Screen(name="Home", description="Home", is_main_page=True, view_elements={recent}),
    }),
    admin,
})
shop = DomainModel(name="Shop", types={customer})
'''

DOMAIN_ONLY = '''\
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

book = Class(name="Book", attributes={Property(name="title", type=StringType)})
library = DomainModel(name="Library", types={book})
'''


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


@pytest.fixture
def starter(besser, tmp_path):
    """A project made with 'besser init --kind gui': model.py holds the Library and its two screens."""
    assert besser("init", "--kind", "gui").returncode == 0
    return tmp_path / "model.py"


@pytest.fixture
def change(besser):
    """Run ``besser model ARGS`` and check it succeeded with one line; returns that line."""
    def run(*args, stdin=""):
        result = besser("model", *args, stdin=stdin, output=None)
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(result.stdout.splitlines()) == 1, result.stdout
        return result.stdout.strip()
    return run


@pytest.fixture
def app(besser, tmp_path):
    """Validate model.py, generate the web_app from it (or its frontend, ``react``) into a new folder, and return
    its pages (name -> text, with the menu they share in its place) and its App.tsx."""
    count = iter(range(100))

    def run(generator="web_app"):
        assert besser("validate", "model.py").returncode == 0
        out = f"out{next(count)}"
        source = tmp_path / out / ("frontend/src" if generator == "web_app" else "src")
        generated = besser("generate", generator, "model.py", "-o", out)
        assert generated.returncode == 0, generated.stdout + generated.stderr
        pages = {path.stem: path.read_text(encoding="utf-8")
                 for path in (source / "pages").glob("*.tsx")}
        shared = source / "components" / "Navigation.tsx"
        if shared.is_file():
            menu = re.search(r"<nav.*</nav>", shared.read_text(encoding="utf-8"), re.S)[0]
            pages = {name: re.sub(r"<Navigation\b[^>]*/>", lambda _: menu, page) for name, page in pages.items()}
        return pages, (source / "App.tsx").read_text(encoding="utf-8"), tmp_path / out
    return run


def _columns(page: str) -> list[str]:
    """The labels of the table columns of a page (not those of its create/edit form)."""
    return re.findall(r'"label": "([^"]*)",\s*"column_type"', page)


def test_add_class_with_screen_makes_a_page_the_main_page_opens(starter, change, app):
    line = change("add-class", "Publisher", "name:str", "country:str", "--screen")
    assert line == ("model.py: added class Publisher with 2 attributes; added screen Publishers "
                    "at /publishers (table of Publisher: name, country; button on Authors)")
    pages, routes, _ = app()
    assert _columns(pages["Publishers"]) == ["Name", "Country"]
    assert '"actionButtons": true' in pages["Publishers"]  # add, edit and delete
    assert '<Route path="/publishers"' in routes
    assert 'navigate("/publishers")' in pages["Authors"]
    # The starter's style: a variable per attribute, which the columns refer to.
    assert 'publisher = Class(name="Publisher", attributes={publisher_name, publisher_country})' in starter.read_text()


def test_add_attribute_adds_its_column(starter, change, app):
    line = change("add-attribute", "Author", "bio:str?", "active:bool=true")
    assert line == "model.py: added Author.bio:str?, active:bool=true; columns added to table author_table"
    pages, _, _ = app()
    assert _columns(pages["Authors"]) == ["Name", "Email", "Bio", "Active"]


def test_an_enumeration_attribute_is_a_column_too(starter, change, app):
    line = change("batch", stdin="set-enum Genre NOVEL POETRY ESSAY\nadd-attribute Book genre:Genre?\n")
    assert line.endswith("added Book.genre:Genre?; column added to table book_table")
    pages, _, _ = app()
    assert _columns(pages["Books"]) == ["Title", "Pages", "Genre"]


def test_rename_a_class_renames_the_page_titled_after_it(starter, change, app):
    line = change("rename", "Author", "Writer")
    assert "GUI titles Authors -> Writers" in line
    pages, routes, _ = app()
    assert "Authors" not in pages and _columns(pages["Writers"]) == ["Name", "Email"]
    assert '<Route path="/Writers"' in routes and '"Authors"' not in pages["Writers"]


def test_remove_an_attribute_removes_its_column(starter, change, app):
    # Before: refused, "Author.email is still used on line 52" (the column referred to it).
    assert change("remove", "Author.email") == "model.py: removed Author.email; its column from table author_table"
    pages, _, out = app()
    assert _columns(pages["Authors"]) == ["Name"]
    assert "email" not in pages["Authors"] and "email" not in (out / "backend" / "pydantic_classes.py").read_text()


def test_rename_an_attribute_relabels_a_column_labelled_after_it(starter, change, app):
    assert change("rename", "Author.email", "mail").endswith("; column Email -> Mail in table author_table")
    pages, _, _ = app()
    assert _columns(pages["Authors"]) == ["Name", "Mail"]


def test_a_loan_of_one_book_and_one_member_with_its_page(starter, change, app):
    line = change("batch", stdin=(
        "add-class Member name:str --screen\n"
        "add-class Loan due:date --screen\n"
        "add-association loan_book loans:Loan[*] book:Book[1]\n"
        "add-association loan_member loans:Loan[*] member:Member[1]\n"))
    assert "added screen Loans" in line and "added screen Members" in line
    pages, routes, _ = app()
    assert _columns(pages["Loans"]) == ["Due", "Book", "Member"]
    assert '"entity": "Book"' in pages["Loans"] and '"entity": "Member"' in pages["Loans"]  # the form picks them
    assert 'navigate("/loans")' in pages["Authors"] and '<Route path="/members"' in routes


def test_batch_adds_a_class_its_association_and_its_screen(starter, change, app):
    line = change("batch", stdin=(
        "add-class Review stars:int\n"
        "add-association book_reviews reviews:Review[*] book:Book[1]\n"
        "add-screen Review --title 'Book reviews'\n"))
    assert line.endswith("added screen BookReviews titled 'Book reviews' at /bookreviews "
                         "(table of Review: stars; button on Authors); added column Book (book.title) to table review_table")
    pages, _, _ = app()
    assert _columns(pages["BookReviews"]) == ["Stars", "Book"]


def test_a_button_to_a_page_looks_like_one(starter, change, app):
    # Without classes, Tailwind shows a button as plain text: two of them read "AuthorsBooks".
    change("add-page", "Home", "--main")
    pages = app()[0]
    buttons = [line for page in pages.values() for line in page.splitlines() if "<button id=" in line]
    assert len(buttons) == 3 and all("bg-blue-700" in line and "px-4" in line for line in buttons)


def test_remove_a_class_removes_its_screen_and_the_buttons_to_it(starter, change, app):
    line = change("remove", "Book")
    assert line == ("model.py: removed Book and association book_authors; and table book_table, screen Books, "
                    "button to_books")
    pages, routes, _ = app()
    assert set(pages) == {"Authors"} and "/Books" not in routes + pages["Authors"]


@pytest.mark.parametrize("class_name, title", [
    ("Person", "People"), ("Shelf", "Shelves"), ("News", "News"), ("Categories", "Categories"),
    ("Child", "Children"), ("SalesPerson", "SalesPeople"), ("Knife", "Knives"), ("Category", "Categories"),
    ("Box", "Boxes"), ("Status", "Statuses"),
])
def test_a_page_is_titled_with_the_plural_of_its_class(starter, change, class_name, title):
    # Before: Persons, Shelfs, Newses, Categorieses.
    line = change("add-class", class_name, "code:str", "--screen")
    assert f"added screen {title} at /{title.lower()} (table of {class_name}: code;" in line
    assert f'description="Go to the {title.lower()}", label="{title}"' in starter.read_text()


def test_a_class_named_as_its_own_plural_keeps_its_page_titled_after_it(starter, change):
    change("add-class", "News", "headline:str", "--screen")
    assert "GUI titles News -> Articles" in change("rename", "News", "Article")


def test_a_class_whose_variable_is_title_can_be_renamed_and_removed(starter, change, tmp_path):
    # Before: the rename turned every title= of the tables into label=, and remove was refused: "'Title' is
    # still used on lines 54, 55, ..." (each title= counted as a use of the variable title).
    change("add-class", "Tag", "code:str")
    assert change("rename", "Tag", "Title").endswith("(variable tag -> title)")
    assert change("rename", "Title", "Label").endswith("(variable title -> label)")
    assert 'title="Authors"' in starter.read_text()
    assert change("remove", "Label") == "model.py: removed Label"


def _form_fields(page: str) -> list[str]:
    """The fields of a page's create/edit form."""
    return re.findall(r'"column_type": "field",\s*"field": "([^"]*)",\s*"label"', page)


def test_a_subclass_page_shows_and_follows_its_inherited_attributes(starter, change, app):
    change("add-class", "Person", "name:str")
    # Before: the table of Student: school, without the name it inherits.
    assert change("add-class", "Student", "school:str", "--parent", "Person", "--screen").endswith(
        "added screen Students at /students (table of Student: name, school; button on Authors)")
    # Before: refused, "Teacher has no attribute for its table to show".
    assert change("add-class", "Teacher", "--parent", "Person", "--screen").endswith(
        "added screen Teachers at /teachers (table of Teacher: name; button on Authors)")
    assert change("add-attribute", "Person", "email:str?") == (
        "model.py: added Person.email:str?; column added to table student_table, teacher_table")
    assert change("rename", "Person.email", "mail").endswith("; column Email -> Mail in table student_table, "
                                                             "teacher_table")
    change("add-class", "Worker", "salary:int", "--screen")
    assert change("add-parent", "Worker", "Person") == (
        "model.py: made Worker a Person; columns name, mail added to table worker_table")
    pages, _, _ = app()
    assert _columns(pages["Students"]) == ["Name", "School", "Mail"]
    assert _columns(pages["Teachers"]) == ["Name", "Mail"]
    assert _columns(pages["Workers"]) == ["Salary", "Name", "Mail"]
    assert sorted(_form_fields(pages["Teachers"])) == ["mail", "name"]  # the form submits the inherited fields
    assert sorted(_form_fields(pages["Workers"])) == ["mail", "name", "salary"]
    assert change("remove", "Person.mail") == (
        "model.py: removed Person.mail; its column from table student_table, teacher_table, worker_table")
    pages, _, _ = app()
    assert _columns(pages["Students"]) == ["Name", "School"] and _form_fields(pages["Teachers"]) == ["name"]


def test_removing_the_main_page_makes_another_the_main_page_with_its_buttons(starter, change, app):
    change("add-class", "Publisher", "name:str", "--screen")
    # Before: "warning: screen Authors was the main page: the app opens on Books now, and the buttons it held
    # are gone"; the Publishers page could not be reached.
    assert change("remove", "Author") == (
        "model.py: removed Author and association book_authors; and table author_table, screen Authors, "
        "button to_books, button to_publishers; Books is the main page now, with a button to Publishers")
    pages, routes, _ = app()
    assert sorted(pages) == ["Books", "Publishers"]
    assert '<Route path="/" element={<Navigate to="/Books" replace />} />' in routes
    assert 'navigate("/publishers")' in pages["Books"]


# The main page shows a class's table; the other screens are written inside their modules.
INLINE_SCREENS = HAND_WRITTEN.replace(
    '        Screen(name="Home", description="Home", is_main_page=True, view_elements={recent}),\n',
    '        Screen(name="Home", description="Home", is_main_page=True, view_elements={recent}),\n'
    '        Screen(name="About", description="About", view_elements=set()),\n',
).replace('admin = Module(name="admin", screens={Screen(name="Customers", description="Customers", '
          'view_elements={everyone})})',
          'admin = Module(name="admin", screens={Screen(name="Archive", description="Archive", view_elements=set())})')


def test_the_new_main_page_written_inline_gets_its_flag_and_buttons(write, besser, change, app, tmp_path):
    write("model.py", INLINE_SCREENS)
    change("add-class", "Order", "number:str", "--screen")  # in the first module, admin, with a variable
    removed = besser("model", "remove", "Customer")
    assert removed.returncode == 0, removed.stderr
    assert removed.stdout == ("model.py: removed Customer; and table everyone, table recent, screen Home, "
                              "button to_orders; Archive is the main page now, with a button to Orders\n")
    assert removed.stderr == ("warning: no button on Archive opens screen About: it has no variable to refer to "
                              "it by; give it one and add the button\n")
    assert re.search(r'Screen\(name="Archive", description="Archive", view_elements=\{to_orders\},\s+is_main_page=True\)',
                     (tmp_path / "model.py").read_text())
    pages, routes, _ = app()
    assert '<Navigate to="/Archive" replace />' in routes and 'navigate("/orders")' in pages["Archive"]


def test_add_screen_is_refused_when_it_cannot_be_made(besser, write, starter):
    def refused(*args):
        result = besser("model", *args)
        assert result.returncode == 2
        return result.stderr

    assert "screen Authors shows Author already" in refused("add-screen", "Author")
    assert besser("model", "add-class", "Tag").returncode == 0
    assert "Tag has no attribute, own or inherited, for its table to show: add one first" in refused(
        "add-screen", "Tag")
    write("model.py", DOMAIN_ONLY)
    assert "model.py has no GUI model: its first page adds one (besser model add-screen CLASS" in refused("add-menu")


def test_the_first_page_adds_the_gui_model(besser, change, app, tmp_path):
    """Before: "a project made with 'besser init --kind gui' has one", so a project started without pages had to
    be started again, or its GUIModel written by hand."""
    assert besser("init").returncode == 0
    first = besser("model", "add-screen", "Book")
    assert first.stdout.startswith("model.py: added GUI model library_gui; added screen Books at /books (table of Book: ")
    assert "no output of besser.toml builds the pages" in first.stderr and 'generator = "web_app"' in first.stderr
    assert "; added page Overview" in change("add-page", "Overview", "--route", "/home", "--main")
    assert besser("validate", "model.py").returncode == 0
    pages, _, _ = app()
    assert _columns(pages["Books"]) == ["Title", "Pages", "Release", "Library"] and "Overview" in pages


@pytest.mark.parametrize("arguments, page", [
    (("add-class", "Shelf", "name:str", "--screen"), "screen Shelves (main page), /shelves"),
    (("add-page", "Overview"), "screen Overview (main page), /overview"),
])
def test_the_first_page_of_a_project_file_joins_its_project(besser, change, arguments, page):
    assert besser("new", "model.py", "--kind", "project").returncode == 0
    assert "added GUI model library_gui; " in change(*arguments)
    assert page in besser("info", "model.py").stdout


def test_a_hand_written_gui_model_follows_its_class(write, change, app, tmp_path):
    write("model.py", HAND_WRITTEN)
    line = change("add-attribute", "Customer", "email:str?")
    assert line == "model.py: added Customer.email:str?; column added to table everyone, recent"
    pages, _, _ = app()
    assert _columns(pages["Customers"]) == ["Name", "Age", "Email"]
    assert _columns(pages["Home"]) == ["Who", "Email"]

    assert change("remove", "Customer.age").endswith("; its column from table everyone")
    line = change("rename", "Customer", "Client")
    assert "GUI titles Customers -> Clients" in line
    text = (tmp_path / "model.py").read_text()
    assert 'title="Recent customers"' in text and 'Screen(name="Clients", description="Clients"' in text
    pages, _, _ = app()
    assert _columns(pages["Clients"]) == ["Name", "Email"] and "Customers" not in pages


def test_a_column_relabelled_in_several_tables_is_named_once(write, change):
    # Before: "...; column Name -> Full name; column Name -> Full name", once per table.
    write("model.py", HAND_WRITTEN.replace('label="Who"', 'label="Name"'))
    assert change("rename", "Customer.name", "full_name") == (
        "model.py: renamed Customer.name to Customer.full_name; column Name -> Full name in table everyone, recent")


def test_a_column_appended_or_added_to_a_list_is_relabelled_too(write, besser, change, app, tmp_path):
    # Before: "renamed Customer.name to Customer.full_name" alone: no column relabelled, and nothing said.
    write("model.py", HAND_WRITTEN.replace(
        'columns=[FieldColumn(label="Who", field=customer_name)])',
        'columns=[FieldColumn(label="Name", field=customer_name)] + [FieldColumn(label="Age", field=customer_age)])',
    ) + 'everyone.columns.append(FieldColumn("Name", customer_name))\n')
    assert change("rename", "Customer.name", "full_name") == (
        "model.py: renamed Customer.name to Customer.full_name; column Name -> Full name in table everyone, recent")
    text = (tmp_path / "model.py").read_text()
    assert 'columns=[FieldColumn(label="Full name", field=customer_name)] + [' in text
    assert 'everyone.columns.append(FieldColumn("Full name", customer_name))' in text
    pages, _, _ = app()
    assert _columns(pages["Home"]) == ["Full name", "Age"]
    assert _columns(pages["Customers"]) == ["Full name", "Age", "Full name"]
    # A column the file builds with an expression keeps its label, and the warning says so.
    with (tmp_path / "model.py").open("a", encoding="utf-8") as file:
        file.write('recent.columns.append(FieldColumn(label="Age", field=globals()["customer_age"]))\n')
    renamed = besser("model", "rename", "Customer.age", "years")
    assert renamed.returncode == 0
    assert renamed.stdout.endswith("; column Age -> Years in table everyone, recent\n")
    assert ("warning: the column Age of table recent keeps its label: it is not written as "
            "FieldColumn(label=..., field=<variable>); relabel it by hand") in renamed.stderr


def test_a_screen_goes_in_the_first_module_and_the_main_page_inline_gets_its_button(write, change, app, tmp_path):
    write("model.py", HAND_WRITTEN)
    line = change("add-class", "Order", "number:str", "--screen")
    assert line.endswith("added screen Orders at /orders (table of Order: number; button on Home)")
    text = (tmp_path / "model.py").read_text()
    assert "admin = Module(name=\"admin\", screens={Screen(" in text and "order_screen})" in text
    pages, routes, _ = app()
    assert _columns(pages["Orders"]) == ["Number"] and 'navigate("/orders")' in pages["Home"]


def test_a_table_whose_columns_are_not_one_list_gets_its_column_appended(write, change, app, tmp_path):
    # Before: refused, "the change would break model.py (... keyword argument repeated: columns)".
    write("model.py", HAND_WRITTEN.replace(
        'columns=[FieldColumn(label="Who", field=customer_name)])',
        'columns=[FieldColumn(label="Who", field=customer_name)] + [])'))
    line = change("add-attribute", "Customer", "email:str?")
    assert line == "model.py: added Customer.email:str?; column added to table everyone, recent"
    assert 'recent.columns.append(FieldColumn(label="Email", field=customer_email))' in (
        tmp_path / "model.py").read_text()
    pages, _, _ = app()
    assert _columns(pages["Home"]) == ["Who", "Email"]


def test_use_names_the_gui_model_a_screen_goes_in(starter, besser, change, app):
    with starter.open("a", encoding="utf-8") as file:
        file.write('admin_gui = GUIModel(name="AdminApp", package="admin", versionCode="1", versionName="1.0", '
                   'description="Admin", modules={Module(name="admin_module", screens={Screen(\n'
                   '    name="Start", description="Start", is_main_page=True, view_elements=set())})})\n')
    refused = besser("model", "add-screen", "Book", "--title", "Catalog")
    assert refused.returncode == 2 and "name one with --use (library_gui, admin_gui)" in refused.stderr
    # What the message says to do: before, "model.py has no domain model named admin_gui".
    line = change("--use", "admin_gui", "add-screen", "Book", "--title", "Catalog")
    assert line == ("model.py: added menu menu to Start; "
                    "added screen Catalog at /catalog (table of Book: title, pages; in menu menu)")
    assert besser("validate", "model.py").returncode == 0


def test_a_screen_whose_route_differs_only_in_case_is_refused(besser, starter, change, app):
    # The generated app's routes ignore case: /BOOKS would open the Books page, and the new one never.
    assert change("add-class", "Shelf", "code:str").startswith("model.py: added class Shelf")
    refused = besser("model", "add-screen", "Shelf", "--title", "BOOKS")
    assert refused.returncode == 2
    assert "LibraryApp has a screen named 'Books' already: give another --title" in refused.stderr
    # Nor does a renamed class take such a name for its screen.
    assert change("add-class", "Box", "code:str", "--screen").endswith("button on Authors)")
    renamed = besser("model", "rename", "Box", "BOOK")
    assert renamed.returncode == 0 and renamed.stdout == "model.py: renamed Box to BOOK\n"
    # Before: the table was titled BOOKs and the rest kept Boxes: one page, two names.
    assert renamed.stderr == ("warning: screen Boxes keeps its titles, as do its heading, tables and the buttons "
                              "that open it: BOOKs would be the route or page file of screen Books (they ignore case)\n")
    pages, routes, _ = app("react")  # a backend is refused: its tables ignore case too
    assert '<Route path="/boxes"' in routes and "/BOOKS" not in routes
    assert 'title="Boxes"' in pages["Boxes"] and '{"Boxes"}' in pages["Boxes"] and "BOOKs" not in pages["Boxes"]
    assert '"Boxes"' in pages["Authors"] and "BOOKs" not in pages["Authors"]  # the button that opens it
    assert "GUI titles Authors -> AUTHORs" in change("rename", "Author", "AUTHOR")  # its own route, but for case


def test_a_screen_whose_page_file_differs_only_in_case_is_refused(besser, starter, change, app):
    # The React generator names a page file after its title in PascalCase with inner words lowercased:
    # OrderLines -> Orderlines.tsx, Order_lines -> OrderLines.tsx, one file on macOS or Windows.
    assert change("add-class", "OrderLine", "x:str", "--screen").endswith(
        "added screen OrderLines at /orderlines (table of OrderLine: x; button on Authors)")
    assert change("add-class", "Item", "y:str").startswith("model.py: added class Item")
    refused = besser("model", "add-screen", "Item", "--title", "Order_lines")
    # Before: added, and the app had pages/Orderlines.tsx and pages/OrderLines.tsx.
    assert refused.returncode == 2
    assert "LibraryApp has a screen named 'OrderLines' already: give another --title" in refused.stderr
    # Nor does a renamed class's screen take such a name.
    renamed = besser("model", "rename", "Book", "Order_line")
    assert renamed.returncode == 0 and ("screen Books keeps its titles, as do its heading, tables and the buttons "
                                        "that open it: Order_lines would be the route or page file of screen "
                                        "OrderLines") in renamed.stderr
    pages, _, _ = app()
    assert sorted(pages) == ["Authors", "Books", "Orderlines"]


# ── routes, a menu, columns of related objects, cards and charts ────────────
#
# Why: a coding agent given an ordinary specification (pages at fixed routes, a menu on every page, a
# dashboard, the name of a related object in a table) had only add-screen. In two measured runs it left
# the model: once it wrote the GUI part of model.py by hand, after which add-attribute was refused
# ("cannot find where 'deal_table' is written in model.py; edit it by hand"); once it wrote a whole
# React frontend, and the model no longer drove the pages.


def _links(page: str) -> list[tuple[str, str]]:
    """The links of a page's menu: (address, label). A link to a page also has the router's onClick."""
    return re.findall(r'<a href="([^"]*)".*?>\{"([^"]*)"\}</a>', page)


def test_a_new_screen_is_at_its_title_in_lower_case_or_at_the_route_asked_for(starter, change, besser, app):
    assert change("add-class", "Publisher", "name:str", "--screen").endswith(
        "added screen Publishers at /publishers (table of Publisher: name; button on Authors)")
    assert change("add-class", "Shelf", "code:str").startswith("model.py: added class Shelf")
    assert "added screen Shelves at /library/shelves" in change("add-screen", "Shelf", "--route", "/library/shelves")
    _, routes, _ = app()
    assert '<Route path="/publishers"' in routes and '<Route path="/library/shelves"' in routes

    assert change("add-class", "Tag", "label:str").startswith("model.py: added class Tag")
    taken = besser("model", "add-screen", "Tag", "--route", "/PUBLISHERS")
    assert taken.returncode == 2
    assert "screen Publishers of LibraryApp is at /publishers already: give another --route" in taken.stderr
    bad = besser("model", "add-screen", "Tag", "--route", "tags")
    assert bad.returncode == 2 and "'tags' is not a route: write /name or /group/name" in bad.stderr


def test_a_menu_names_once_each_page_its_buttons_opened(starter, change):
    # Before: with a button to Books on two pages, "it replaces the buttons to Authors, Books, Books".
    change("add-page", "Overview", "--route", "/overview", "--main")
    assert change("add-menu").endswith("; it replaces the buttons to Authors, Books")


def test_a_menu_links_every_page_from_every_page_and_follows_the_screens(starter, change, besser, app):
    # The menu replaces the starter's button to Books: beside it, the button was a second navigation.
    assert change("add-menu") == "model.py: added menu menu to Authors, Books; it replaces the button to Books"
    pages, _, _ = app()
    assert "to_books" not in pages["Authors"]
    for page in ("Authors", "Books"):
        assert _links(pages[page]) == [("/Authors", "Authors"), ("/Books", "Books")]
        # Before: the generator compared the menu's order with the None of the other elements and crashed.
        assert pages[page].index('<nav id="menu"') < pages[page].index(f'id="{page.lower()[:-1]}_heading"')

    # A new page joins the menu and shows it; it needs no button on the main page.
    line = change("add-class", "Publisher", "name:str", "--screen")
    assert line.endswith("added screen Publishers at /publishers (table of Publisher: name; in menu menu)")
    pages, _, _ = app()
    assert all(("/publishers", "Publishers") in _links(page) for page in pages.values())
    assert "to_publishers" not in pages["Authors"]

    # A renamed class's page is renamed in the menu too, and a removed one leaves it.
    assert "GUI titles Publishers -> Editors" in change("rename", "Publisher", "Editor")
    pages, routes, _ = app()
    assert ("/editors", "Editors") in _links(pages["Authors"]) and '<Route path="/editors"' in routes
    removed = change("remove", "Editor")
    assert "screen Editors" in removed
    pages, _, _ = app()
    assert sorted(pages) == ["Authors", "Books"]
    assert _links(pages["Books"]) == [("/Authors", "Authors"), ("/Books", "Books")]

    assert change("add-menu") == "model.py: menu menu links the screens of LibraryApp already (no change)"


def test_a_menu_added_before_the_pages_is_on_each_of_them(starter, change, app):
    change("remove", "Book")
    change("remove", "Author")
    assert change("add-menu") == "model.py: added menu menu (no screen yet: each new one joins it)"
    assert change("add-class", "Company", "name:str", "--screen").endswith(
        "added screen Companies at /companies (table of Company: name; the main page, in menu menu)")
    assert change("add-class", "Deal", "title:str", "--screen").endswith("in menu menu)")
    pages, _, _ = app()
    assert _links(pages["Companies"]) == _links(pages["Deals"]) == [("/companies", "Companies"), ("/deals", "Deals")]


def test_a_column_shows_an_attribute_of_the_related_object(starter, change, besser, app):
    change("add-class", "Publisher", "name:str", "city:str", "--screen")
    change("add-association", "book_publisher", "books:Book[*]", "publisher:Publisher[0..1]", "--no-related")
    assert change("add-column", "Book", "publisher.name") == (
        "model.py: added column Publisher (publisher.name) to table book_table")
    assert change("add-column", "Book", "publisher.city", "--label", "Published in") == (
        "model.py: added column Published in (publisher.city) to table book_table")
    pages, _, _ = app()
    assert _columns(pages["Books"]) == ["Title", "Pages", "Publisher", "Published in"]
    assert re.search(r'"label": "Publisher",\s*"column_type": "lookup"', pages["Books"])
    info = besser("info", "model.py").stdout
    assert "Book table book_table (title, pages, publisher.name, publisher.city)" in info

    for arguments, said in [
        (("Book", "authors.name"), "Book.authors is [1..*]: a column shows one object"),
        (("Book", "publisher.country"), "Publisher has no attribute 'country' (its attributes: city, name)"),
        (("Book", "nothing"), "'nothing' is not end.attribute of Book"),
    ]:
        refused = besser("model", "add-column", *arguments)
        assert refused.returncode == 2 and said in refused.stderr, refused.stderr
    # The removed attribute's column goes with it, as a table's own columns do.
    assert "its column from table book_table" in change("remove", "Publisher.city")
    pages, _, _ = app()
    assert _columns(pages["Books"]) == ["Title", "Pages", "Publisher"]


CONTACTS = """\
remove Book
remove Author
add-class Company website:str name:str --screen
add-class Contact email:str phone:str --screen
add-association employment "contacts:Contact[*]" "employer:Company[0..1]"
add-class Deal amount:float
add-association deal_contact "deals:Deal[*]" "primaryContact:Contact[1]"
add-screen Deal
"""


def test_the_linked_record_and_the_menu_come_without_being_asked_for(starter, change, app):
    """Before: each needed a command of its own, and a model made without them had to be repaired."""
    line = change("batch", stdin=CONTACTS)
    assert "added column Employer (employer.name) to table contact_table" in line  # a page that is there
    assert line.endswith("added column Primary contact (primaryContact.email) to table deal_table")  # a new one
    pages, _, _ = app()
    assert _columns(pages["Contacts"]) == ["Email", "Phone", "Employer"]
    assert _columns(pages["Deals"]) == ["Amount", "Primary contact"]
    assert all([link for link, _ in _links(page)] == ["/companies", "/contacts", "/deals"] for page in pages.values())
    assert "(no change)" in change("add-menu") and "(no change)" in change("add-column", "Contact", "employer.name")


def test_a_switch_leaves_the_linked_record_or_the_menu_out(starter, change, app):
    line = change("batch", stdin=CONTACTS.replace('[0..1]"', '[0..1]" --no-related').replace(
        "phone:str --screen", "phone:str --no-menu").replace("add-screen Deal", "add-screen Deal --no-related"))
    assert "added column" not in line and "added menu" not in line and "button on Companies" in line
    pages, _, _ = app()
    assert _columns(pages["Contacts"]) == ["Email", "Phone"] and _columns(pages["Deals"]) == ["Amount"]
    assert not any(_links(page) for page in pages.values())


@pytest.mark.parametrize("first, columns", [
    ("--no-related", ["Email", "Phone"]), ("", ["Email", "Phone", "Employer"])])
def test_a_second_page_of_a_class_leaves_the_table_of_the_first_as_it_is(starter, change, app, first, columns):
    """Before: the first page got the column too, also where --no-related had left it out."""
    change("batch", stdin="add-class Company name:str --screen\nadd-class Contact email:str phone:str\n"
                          "add-association employment contacts:Contact[*] employer:Company[0..1]\n"
                          f"add-screen Contact {first}\n")

    def table():
        return re.search(r"^contact_table = .*?^\)\n", starter.read_text(encoding="utf-8"), re.M | re.S)[0]
    written, (pages, _, _) = table(), app()
    assert _columns(pages["Contacts"]) == columns
    line = change("add-screen", "Contact", "--title", "Reachable", "--where", "phone != '0'")
    assert line.endswith("added column Employer (employer.name) to table contact_table_2")
    change("add-screen", "Contact", "--title", "Unreachable", "--where", "phone == '0'", "--no-related")
    after, _, _ = app()
    assert table() == written and after["Contacts"] == pages["Contacts"]
    assert _columns(after["Reachable"]) == ["Email", "Phone", "Employer"]
    assert _columns(after["Unreachable"]) == ["Email", "Phone"]
    # The command itself still means every table of the class that lacks the column.
    asked = change("add-column", "Contact", "employer.name")
    assert asked.endswith("to table contact_table, contact_table_3" if first else "to table contact_table_3")


def test_the_second_page_brings_no_second_navigation(starter, change, app):
    """A page that links itself has a navigation; one with a button to another page has a second page already."""
    assert "button on Authors" in change("add-page", "Overview")
    change("batch", stdin="remove-page Overview\nremove-page Books\nadd-link Authors Home /Authors\n")
    assert "button on Authors" in change("add-page", "Overview")


def test_a_hand_written_first_page_gets_the_menu(write, change, app):
    write("model.py", HAND_WRITTEN)
    change("remove-page", "Home")
    assert change("add-page", "Overview").endswith("added page Overview at /overview (in menu menu)")
    pages, _, _ = app()
    assert all(len(_links(page)) == 2 for page in pages.values())


def test_an_association_below_the_table_is_added_and_its_missing_column_said(write, besser, app):
    """The hand-written file defines its domain model after its tables."""
    write("model.py", HAND_WRITTEN)
    assert besser("model", "add-class", "Region", "name:str").returncode == 0
    added = besser("model", "add-association", "living", "customers:Customer[*]", "region:Region[1]", output=None)
    assert added.returncode == 0 and "added association living" in added.stdout
    assert "the table of Customer does not show region: " in added.stderr
    app()


def test_the_column_of_a_linked_record_is_relabelled_and_joined_by_another(starter, change, app):
    change("batch", stdin=CONTACTS)
    assert change("add-column", "Contact", "employer.website") == (
        "model.py: added column Employer website (employer.website) to table contact_table")
    assert change("add-column", "Contact", "employer.name", "--label", "Company") == (
        "model.py: column employer.name of table contact_table is labelled Company now")
    assert change("rename", "Deal.primaryContact", "person").endswith(
        "; column Primary contact -> Person in table deal_table")
    pages, _, _ = app()
    assert _columns(pages["Contacts"]) == ["Email", "Phone", "Company", "Employer website"]
    assert _columns(pages["Deals"]) == ["Amount", "Person"]


def test_an_end_to_the_class_itself_and_an_inherited_one_are_columns(starter, change, app):
    change("batch", stdin="add-class Person name:str --screen\n"
                          "add-class Doctor ward:int --parent Person --screen\n"
                          "add-association mentoring mentor:Person[0..1] mentees:Person[*]\n"
                          "add-class Nurse shift:int --parent Person --screen\n")
    pages, _, _ = app()
    assert _columns(pages["People"]) == ["Name", "Mentor"]
    assert _columns(pages["Doctors"]) == ["Name", "Ward", "Mentor"]
    assert _columns(pages["Nurses"]) == ["Name", "Shift", "Mentor"]


@pytest.mark.parametrize("arguments, name, route, title", [
    # As agents write it first, with the options of add-screen. Before: "unrecognized arguments: --title".
    (("Overview", "--route", "/home", "--title", "Library overview", "--main"), "Overview", "/home", "Library overview"),
    (("--title", "Library overview"), "LibraryOverview", "/libraryoverview", "Library overview"),
    (("--title", "Library overview", "Overview"), "Overview", "/overview", "Library overview"),
    # As before, also after an option (argparse of Python 3.11 leaves it over).
    (("--route", "/home", "Library overview"), "LibraryOverview", "/home", "Library overview"),
])
def test_a_page_takes_its_title_as_an_option_too(starter, change, app, arguments, name, route, title):
    assert f"added page {name} at {route} (" in change("add-page", *arguments)
    change("add-card", name, "Books", "count:Book")
    page = app()[0]["LibraryOverview"]  # its file is named after the title
    assert f'className="text-2xl font-bold text-slate-900 mb-4">{{"{title}"}}</h1>' in page


def test_a_page_without_a_title_is_refused(starter, besser):
    before = starter.read_text(encoding="utf-8")
    for run in (besser("model", "add-page", "--main"), besser("model", "batch", "-", stdin="add-page --route /home\n")):
        assert run.returncode == 2 and "a page needs a title; write: besser model add-page TITLE" in run.stderr
    assert starter.read_text(encoding="utf-8") == before


def test_a_column_of_the_class_itself_gets_the_label_asked_for(starter, change, app):
    # Before: "Book.pages is a column of its table already (no change)", and a label nobody could change.
    assert change("add-column", "Book", "pages", "--label", "Length") == (
        "model.py: column pages of table book_table is labelled Length now")
    assert _columns(app()[0]["Books"])[:2] == ["Title", "Length"]
    for again in ((), ("--label", "Length")):
        assert change("add-column", "Book", "pages", *again).endswith("is a column of its table already (no change)")


def test_a_column_added_for_an_attribute_has_the_label_asked_for(write, change):
    # Before: the column was added as "Age", and --label left out without a word.
    write("model.py", HAND_WRITTEN)
    assert "added column Years to table recent" in change("add-column", "Customer", "age", "--label", "Years")


def test_a_page_with_cards_and_a_chart(starter, change, besser, app):
    change("set-enum", "Genre", "NOVEL", "ESSAY")
    change("add-attribute", "Book", "genre:Genre", "price:float", "lent:bool")
    assert change("add-menu").startswith("model.py: added menu menu")
    assert change("add-page", "Library overview", "--route", "/overview", "--main") == (
        "model.py: added page LibraryOverview at /overview (the main page, in menu menu)")
    # The screen is named by its name, its title or its route.
    assert change("add-card", "LibraryOverview", "Books", "count:Book") == (
        "model.py: added card 'Books' to screen LibraryOverview (count of Book)")
    assert change("add-card", "library overview", "Novels value", "sum:Book.price",
                  "--where", "genre = NOVEL and lent == false") == (
        "model.py: added card 'Novels value' to screen LibraryOverview "
        "(sum of Book.price where genre == 'NOVEL' and lent == false)")
    assert change("add-chart", "/overview", "Pages by genre", "sum:Book.pages", "--by", "genre") == (
        "model.py: added bar chart 'Pages by genre' to screen LibraryOverview (sum of Book.pages by genre)")
    assert "added pie chart 'Books by genre'" in change("add-chart", "/overview", "Books by genre", "count:Book",
                                                         "--by", "genre", "--kind", "pie")
    pages, routes, _ = app()
    page = pages["LibraryOverview"]
    assert '<Route path="/overview"' in routes and '<Navigate to="/overview" replace />' in routes
    # In the order they were added, after the menu and the heading.
    order = [page.index(text) for text in ('<nav id="menu"', 'id="library_overview_heading"', 'id="books"',
                                           'id="novels_value"', 'id="pages_by_genre"', 'id="books_by_genre"')]
    assert order == sorted(order)
    assert '"filter_expression": "genre == \'NOVEL\' and lent == false"' in page
    assert re.search(r'"label_field": "genre",\s*"data_field": "pages",\s*"aggregation": "sum"', page)
    assert 'chartType="pie-chart"' in page and '"showTrend": false' in page
    info = besser("info", "model.py").stdout
    assert ("    screen LibraryOverview (main page), /overview: card 'Books' (count:Book); card 'Novels value' "
            "(sum:Book.price where genre == 'NOVEL' and lent == false); bar chart 'Pages by genre' "
            "(sum:Book.pages by genre); pie chart 'Books by genre' (count:Book by genre); menu\n") in info
    assert "    screen Authors, /Authors:" in info  # no longer the main page


@pytest.mark.parametrize("arguments, said", [
    (("Books", "T", "total:Book.pages"), "'total:Book.pages' is not a value: write sum:Class.attribute"),
    (("Books", "T", "sum:Book"), "'sum:Book': sum is of an attribute, as sum:Book.attribute"),
    (("Books", "T", "sum:Book.title"), "Book.title is str: sum is of an int or float attribute"),
    (("Nowhere", "T", "count:Book"), "LibraryApp has no screen 'Nowhere' (its screens: Authors (/Authors), "
                                     "Books (/Books)); 'besser model add-page' adds one"),
    # The generated pages would drop these conditions without a word, and show the unfiltered number.
    (("Books", "T", "count:Book", "--where", "pages > 100 or pages < 10"), "the pages cannot read 'or'"),
    (("Books", "T", "count:Book", "--where", "pages > many"), "pages is a number, 'many' is not"),
    (("Books", "T", "count:Book", "--where", "weight > 1"), "'weight > 1' is not a condition on Book"),
    (("Books", "T", "count:Book", "--where", "pages"), "'pages' is not a condition on Book"),
])
def test_a_card_that_cannot_work_is_refused(starter, besser, arguments, said):
    before = starter.read_text(encoding="utf-8")
    refused = besser("model", "add-card", *arguments)
    assert refused.returncode == 2 and said in refused.stderr, refused.stderr
    assert starter.read_text(encoding="utf-8") == before


def test_a_renamed_class_moves_its_page_unless_told_to_keep_it(starter, change, app):
    change("add-menu")
    change("add-class", "Contact", "name:str", "--screen")
    # Why: "rename the entity, the page keeps its route and title" is an ordinary request, and there was
    # no way to say so: the page moved to /people and the old address opened the main page.
    assert change("rename", "Contact", "Person", "--keep-pages") == (
        "model.py: renamed Contact to Person (variable contact -> person)")
    pages, routes, _ = app()
    assert '<Route path="/contacts"' in routes and 'title="Contacts"' in pages["Contacts"]
    assert ("/contacts", "Contacts") in _links(pages["Authors"])
    assert '"entity": "Person"' in pages["Contacts"]

    # Without it the page follows its class, route included, and the line says how to keep it.
    change("add-class", "Order", "number:str", "--screen")
    line = change("rename", "Order", "Purchase")
    assert line.endswith("GUI titles Orders -> Purchases, route /orders -> /purchases (--keep-pages keeps them)")
    pages, routes, _ = app()
    assert '<Route path="/purchases"' in routes and ("/purchases", "Purchases") in _links(pages["Contacts"])


def test_a_link_on_a_page(starter, change, besser, app):
    assert change("add-link", "Books", "Export CSV", "http://localhost:8000/book/export/csv/") == (
        "model.py: added link 'Export CSV' to screen Books (http://localhost:8000/book/export/csv/)")
    pages, _, _ = app()
    assert re.search(r'<a id="export_csv"[^>]*href="http://localhost:8000/book/export/csv/"', pages["Books"])
    for arguments, said in [(("Books", "Export CSV", "/x"), "screen Books has a link 'Export CSV' already"),
                            (("Books", "Other", "book/export"), "'book/export' is not an address")]:
        refused = besser("model", "add-link", *arguments)
        assert refused.returncode == 2 and said in refused.stderr, refused.stderr


# ── what a measured run still paid for (ten sessions read call by call) ─────


def test_a_derived_attribute_is_the_servers_to_compute(starter, change, besser, write, tmp_path):
    # Why: "fullName is computed by the server, clients never send it". Without --derived the generated
    # test sent fullName and expected it back, and the agent wrote a middleware to get round it.
    assert change("add-attribute", "Author", "fullName:str", "--derived") == (
        "model.py: added Author.fullName:str (derived); column added to table author_table")
    assert "is_derived=True" in (tmp_path / "model.py").read_text(encoding="utf-8")
    assert "class Author: name:str, email:str, fullName:str (derived)" in besser("info", "model.py").stdout
    assert besser("apply").returncode == 0
    write("web_app/backend/extensions.py", '''
        from sqlalchemy import event
        from sql_alchemy import Author


        @event.listens_for(Author, "before_insert")
        @event.listens_for(Author, "before_update")
        def full_name(mapper, connection, target):
            target.fullName = f"{target.name} <{target.email}>"


        def setup(app):
            pass
    ''')
    write("tests/test_full_name.py", '''
        def test_full_name(client):
            made = client.post("/author/", json={"name": "Ada", "email": "a@x", "fullName": "ignored"}).json()
            made = made.get("author", made)
            assert made["fullName"] == "Ada <a@x>"
            assert client.put(f"/author/{made['id']}/", json={"name": "Bo", "email": "b@x"}).status_code == 200
            got = client.get(f"/author/{made['id']}/").json()
            assert got.get("author", got)["fullName"] == "Bo <b@x>"
    ''')
    applied = besser("apply", output=None)
    assert applied.returncode == 0, applied.stdout + applied.stderr
    assert "fullName" not in (tmp_path / "web_app/backend/tests/test_generated_api.py").read_text(encoding="utf-8")


def test_a_line_that_changes_nothing_does_not_undo_its_batch(starter, change, besser):
    change("add-menu")
    # Before: "menu menu links the screens already" was an error, and the lines before it in the batch were lost.
    line = change("batch", "-", stdin="add-class Shelf code:str --screen\nadd-menu\nadd-column Shelf code\n")
    assert line.endswith("menu menu links the screens of LibraryApp already (no change); "
                         "Shelf.code is a column of its table already (no change)")
    assert "screen Shelves" in besser("info", "model.py").stdout


def test_a_link_shows_in_info_and_follows_its_class(starter, change, besser):
    change("add-link", "Books", "Export CSV", "http://localhost:8000/book/export/csv/")
    assert "link 'Export CSV' (http://localhost:8000/book/export/csv/)" in besser("info", "model.py").stdout
    # Before: the link kept /book/ after the class and its routes were renamed, and info did not show it.
    assert "; link Export CSV now to /volume/" in change("rename", "Book", "Volume")
    assert "link 'Export CSV' (http://localhost:8000/volume/export/csv/)" in besser("info", "model.py").stdout


def test_a_rename_or_removal_names_the_hand_written_code_left_behind(starter, besser, write):
    assert besser("apply").returncode == 0  # the generated files are recorded: they are not hand-written
    write("web_app/backend/extensions.py", "from sql_alchemy import Book\n\n\ndef setup(app):\n"
                                           "    app.get('/book/count2/')(lambda: Book.pages)\n")
    write("tests/test_mine.py", "def test_it(client):\n    assert client.get('/book/').status_code == 200\n")
    # Before: nothing was said, and the agent searched the project for the old name (three calls in one run).
    renamed = besser("model", "rename", "Book", "Volume")
    assert renamed.returncode == 0
    # Before the lines were printed: only "tests/test_mine.py:2; web_app/backend/extensions.py:1,5", and the
    # next call printed those lines to see what to change (four sessions of two runs).
    assert renamed.stderr == (
        "warning: hand-written code still names Book, on these lines:\n"
        "  tests/test_mine.py:2: assert client.get('/book/').status_code == 200\n"
        "  web_app/backend/extensions.py:1: from sql_alchemy import Book\n"
        "  web_app/backend/extensions.py:5: app.get('/book/count2/')(lambda: Book.pages)\n")
    removed = besser("model", "remove", "Volume.pages")
    assert ("hand-written code still names Volume.pages, on these lines:\n"
            "  web_app/backend/extensions.py:5: app.get('/book/count2/')(lambda: Book.pages)\n") in removed.stderr


@pytest.mark.parametrize("operation", [("rename", "Book.pages", "length"), ("remove", "Book.pages"), ("rename", "Book", "Volume")])
def test_old_records_is_not_among_the_lines_to_change(starter, besser, write, operation):
    """Before: its lines were named too, and changed code runs again: on a column that it made, or on values that it
    converted."""
    write("web_app/backend/extensions.py", "from sql_alchemy import Book\nlongest = Book.pages\n")
    write("web_app/backend/old_records.py", "def update(connection):\n"
                                            "    connection.exec_driver_sql('UPDATE book SET pages = pages * 2')\n")
    said = besser("model", *operation).stderr
    name = operation[1].rpartition(".")[2]
    assert "old_records.py:" not in said and "extensions.py:2: longest = Book.pages\n" in said
    assert (f"warning: web_app/backend/old_records.py has the word '{name}' too, on line 2. If it has run, leave it as it "
            "is or remove it: ") in said


def test_info_names_the_page_of_a_screen_with_another_title(starter, change, besser, app):
    """Before: 'screen Insights' only, while pageTops and pageSections of extensions.tsx take the page's name."""
    change("batch", stdin="add-page Insights --title 'Numbers of the shop' --route /insights\n"
                          "add-page 'API keys'\nadd-page Plain\nset-title Authors 'Our writers'\n")
    info = besser("info", "model.py").stdout
    for shown in ("screen Insights (page NumbersOfTheShop), /insights:", "screen APIKeys (page ApiKeys), ",
                  "screen Authors (page OurWriters)", "screen Plain, "):
        assert shown in info
    [gui] = [model for model in besser("info", "model.py", "--json").json["models"] if "screens" in model]
    pages = app()[0]
    assert {screen["page"] for screen in gui["screens"]} == set(pages)
    assert all(f'<PageExtras page="{name}" top />' in page for name, page in pages.items())


def test_a_rename_names_every_line_that_goes_with_the_old_name(starter, change, besser, write):
    """Before: only the word ``Book`` itself. ``check_Book`` was not named, and the rule did not run any more."""
    change("batch", "-", stdin="add-attribute Book due:date\nadd-class Shelf code:str\n"
                               'add-association shelf_books "shelf:Shelf[0..1]" "volumes:Book[*]"\n')
    assert besser("apply").returncode == 0
    lines = {
        "Book": ["from pydantic_classes import BookCreate", "from routers.book import get_all_book", "def check_Book(book, db):",
                 "def before_delete_Book(book, db):", "KEYS = {'book': 1}", "URL = '/book'", "db.execute('SELECT * FROM book')"],
        "Book.due": ["late = Book.due", "book_filter = {'due_from': 1}"],
        "shelf_books.shelf": ["shelf_books.shelf_id"],
        "shelf_books": ["table = shelf_books"],
        None: ["def helper(book, Booking, NoteBook):", "    return book.title"],
    }
    write("notes.py", "\n".join(line for some in lines.values() for line in some) + "\n")
    page = starter.parent / "web_app/frontend/src/App.tsx"
    page.write_text(page.read_text(encoding="utf-8") + "// my note on bookApi\n", encoding="utf-8")

    for path, new in (("shelf_books.shelf", "rack"), ("shelf_books", "racks"), ("Book.due", "deadline"), ("Book", "Volume")):
        said = besser("model", "rename", path, new).stderr
        for line in lines[path]:
            assert f": {line.strip()}\n" in said, (path, said)
        assert not any(f": {line.strip()}\n" in said for line in lines[None]), said
    assert "App.tsx" in said and "// my note on bookApi" in said  # a line of one's own in a generated file


def test_apply_names_a_rule_of_no_class_and_goes_on(starter, change, besser, write):
    """Before: it ran no test and failed, also for a helper whose name cannot change."""
    toml = (starter.parent / "besser.toml").read_text(encoding="utf-8")
    passing, failing = (re.sub("^(# )?test = .*$", f"test = 'python -c \"{code}\"'", toml, flags=re.M)
                        for code in ("print(1)", "exit(3)"))
    write("besser.toml", passing)
    write("web_app/backend/extensions.py", "def check_Book(book, db):\n    pass\n")
    fits = besser("apply", output=None)
    assert fits.returncode == 0 and "check_Book" not in fits.stdout + fits.stderr
    change("rename", "Book", "Volume")
    said = ("not run, as the model has no such class: check_Book (web_app/backend/extensions.py:1); name each after the "
            "class it is for, or delete it (a helper can stay)")
    lost = besser("apply", output=None)
    assert lost.returncode == 0 and len(lost.stdout.splitlines()) == 1, lost.stdout
    assert said in lost.stdout and lost.stdout.endswith("; tests: 1\n")
    answer = json.loads(besser("--json", "apply").stdout)
    assert answer["ok"] and said in answer["notes"]
    write("besser.toml", failing)
    failed = besser("apply", output=None)
    assert failed.returncode == 1 and "FAILED: tests (exit status 3)" in failed.stdout and said in failed.stdout
    write("besser.toml", passing)
    write("web_app/backend/extensions.py", "def check_Volume(volume, db):\n    pass\n")
    fixed = besser("apply", output=None)
    assert fixed.returncode == 0 and "not run" not in fixed.stdout


def test_apply_names_a_rule_whose_parameters_do_not_fit_and_goes_on(starter, besser, write):
    """Before: only the log of the app said that they never run."""
    toml = (starter.parent / "besser.toml").read_text(encoding="utf-8")
    write("besser.toml", re.sub("^(# )?test = .*$", "test = 'python -c \"print(1)\"'", toml, flags=re.M))
    write("web_app/backend/extensions.py",
          "def check_Book(book, database, before):\n    pass\n\n\ndef before_delete_Book(book):\n    pass\n")
    said = ("not run, because of the parameters: check_Book (web_app/backend/extensions.py:1) works as "
            "def check_Book(record, db, before), before_delete_Book (web_app/backend/extensions.py:5) works as "
            "def before_delete_Book(record, db); 'before' needs a second parameter with db or session in its name "
            "(a helper can stay)")
    named = besser("apply", output=None)
    assert named.returncode == 0 and len(named.stdout.splitlines()) == 1, named.stdout
    assert said in named.stdout and named.stdout.endswith("; tests: 1\n")
    answer = json.loads(besser("--json", "apply").stdout)
    assert answer["ok"] and said in answer["notes"]
    write("web_app/backend/extensions.py",
          "def check_Book(book, db, before):\n    pass\n\n\ndef before_delete_Book(book, db):\n    pass\n")
    fixed = besser("apply", output=None)
    assert fixed.returncode == 0 and "not run" not in fixed.stdout


def test_a_member_with_a_common_name_lists_the_lines_that_name_its_class_and_counts_the_others(starter, change, besser,
                                                                                               write):
    """Before: removing Agent.id printed 20 of the 100 lines of the folder with the word ``id``, none about Agent."""
    change("add-class", "SalesAgent", "id:int")
    change("add-class", "Senior", "level:int", "--parent", "SalesAgent")
    write("jobs.py", "".join(f"order_{n} = {{'id': {n}}}\n" for n in range(30)))
    write("extensions.py", "def key(sales_agent):\n    return sales_agent.id\n\n\ndef top(seniors):\n"
                           "    return seniors[0].id\n\n\nPATH = '/salesagent/{id}/'\n")
    removed = besser("model", "remove", "SalesAgent.id")
    assert removed.stderr == (
        "warning: hand-written code still names SalesAgent.id, on these lines:\n"
        "  extensions.py:2: return sales_agent.id\n"
        "  extensions.py:6: return seniors[0].id\n"
        "  extensions.py:9: PATH = '/salesagent/{id}/'\n"
        "warning: 30 more hand-written lines have the word 'id' but do not name SalesAgent, so they may be about "
        "something else: jobs.py (30)\n")


def test_a_card_a_chart_and_a_link_named_after_a_class_follow_its_rename(starter, change, besser):
    """Before: the page kept a card 'Books' of Volume, though the line said "GUI titles Books -> Volumes", and the
    link went to /Books, which no page had any more."""
    change("add-page", "Overview")
    change("add-card", "Overview", "Books", "count:Book")
    change("add-card", "Overview", "Pages to read", "sum:Book.pages")
    change("add-card", "Overview", "Book", "count:Author")  # of another class: not derived from this one
    change("add-chart", "Overview", "Books", "count:Book", "--by", "title")
    change("add-link", "Overview", "Books", "/Books")
    change("rename", "Book", "Volume")
    shown = besser("info", "model.py").stdout
    assert ("screen Overview, /overview: card 'Volumes' (count:Volume); card 'Pages to read' (sum:Volume.pages); "
            "card 'Book' (count:Author); bar chart 'Volumes' (count:Volume by title); link 'Volumes' (/Volumes)") in shown
    # With --keep-pages they stay, as the page's own titles do.
    change("rename", "Volume", "Tome", "--keep-pages")
    assert "card 'Volumes' (count:Tome)" in besser("info", "model.py").stdout


def test_another_model_file_is_no_hand_written_code(starter, besser, write):
    """The guide says to change every line the warning prints: an agent would edit an unrelated model."""
    assert besser("new", "other.py").returncode == 0
    write("generators/titles.py", "from besser.BUML.metamodel.structural import DomainModel\n\n\n"
                                  "def titles(model: DomainModel):\n    return model.get_class_by_name('Book')\n")
    renamed = besser("model", "rename", "Book", "Volume")
    assert renamed.stderr == ("warning: hand-written code still names Book, on these lines:\n"
                              "  generators/titles.py:5: return model.get_class_by_name('Book')\n")



@pytest.mark.skipif(os.name != "nt", reason="an MSYS shell rewrites arguments on Windows only")
def test_a_route_rewritten_by_git_bash_is_read_as_typed(starter, change, monkeypatch):
    # Git Bash turns the argument /overview into C:/Program Files/Git/overview, and /a/home into A:/home.
    # Before: "'C:/Program Files/Git/overview' is not a route", so the agent set MSYS_NO_PATHCONV and retried.
    monkeypatch.setenv("MSYSTEM", "MINGW64")
    monkeypatch.setenv("EXEPATH", "C:\\Program Files\\Git\\bin")
    assert change("add-page", "Overview", "--route", "C:/Program Files/Git/overview") == (
        "model.py: added page Overview at /overview (button on Authors)")
    assert "to screen Overview" in change("add-card", "C:/Program Files/Git/overview", "Books", "count:Book")
    assert "added page Home at /a/home" in change("add-page", "Home", "--route", "A:/home")


def test_the_pages_the_commands_write_look_finished(starter, change, app):
    # Why: beside an application an LLM wrote by hand for the same request, the generated one looked raw: a
    # bare row of links, a title in plain text, cards one under the other with the chart between them. The
    # generated React app ships Tailwind, so the look is classes on the model's elements.
    change("add-menu")
    change("add-class", "Loan", "amount:float", "days:int", "--screen")
    change("add-page", "Library overview", "--route", "/overview", "--main")
    change("add-chart", "/overview", "Loans by days", "sum:Loan.amount", "--by", "days")
    change("add-card", "/overview", "Lent", "sum:Loan.amount")  # after the chart, and still above it
    change("add-card", "/overview", "Loans", "count:Loan")
    change("add-link", "Loans", "Export", "http://localhost:8000/loan/export/")
    pages, _, _ = app()
    overview, loans = pages["LibraryOverview"], pages["Loans"]
    assert '<nav id="menu" className="bg-slate-900 ' in overview
    assert '<div id="library_overview_page" className="max-w-5xl mx-auto ' in overview
    assert '<h1 id="library_overview_heading" className="text-2xl font-bold ' in overview
    assert '<div id="library_overview_cards" className="grid grid-cols-1 md:grid-cols-3 ' in overview
    assert 'id="loans_by_days" className="bg-white rounded-xl shadow ' in overview
    order = [overview.index(text) for text in ('<nav id="menu"', 'id="library_overview_heading"',
                                               'id="library_overview_cards"', 'id="lent"', 'id="loans"',
                                               'id="loans_by_days"')]
    assert order == sorted(order)
    assert '<h1 id="loan_heading" className="text-2xl font-bold ' in loans
    assert loans.index('id="loan_heading"') < loans.index('id="export"') < loans.index('id="loan_table"')
    # The model changes keep working on such a page: its table still follows its class.
    assert "column added to table loan_table" in change("add-attribute", "Loan", "returned:bool")
    assert "GUI titles Loans -> Lendings, route /loans -> /lendings" in change("rename", "Loan", "Lending")
    pages, _, _ = app()
    assert '<h1 id="loan_heading" className="text-2xl font-bold text-slate-900 mb-4">{"Lendings"}</h1>' in pages["Lendings"]


# A GUI written the way a coding agent wrote it in a measured run: one function builds every screen.
BUILT_BY_A_FUNCTION = '''\
from besser.BUML.metamodel.gui import DataBinding, FieldColumn, GUIModel, Module, Screen, Table
from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, Property, StringType

Deal_title = Property(name="title", type=StringType)
Deal_amount = Property(name="amount", type=FloatType)
Deal = Class(name="Deal", attributes={Deal_title, Deal_amount})
crm = DomainModel(name="Crm", types={Deal})


def entity_screen(key, title, cls, columns):
    table = Table(name=f"{key}_table", title=title, columns=columns)
    table.data_binding = DataBinding(domain_concept=cls)
    return Screen(name=title, description=title, is_main_page=True, view_elements={table})


deal_screen = entity_screen("deal", "Deals", Deal, [
    FieldColumn(label="Title", field=Deal_title),
    FieldColumn(label="Amount", field=Deal_amount),
])
crm_gui = GUIModel(name="CrmApp", package="crm", versionCode="1", versionName="1.0", description="A CRM",
                   modules={Module(name="main", screens={deal_screen})})
'''


def test_an_attribute_is_added_to_a_class_whose_table_a_function_builds(write, besser, app, tmp_path):
    write("model.py", BUILT_BY_A_FUNCTION)
    added = besser("model", "add-attribute", "Deal", "priority:str?")
    # Before: refused whole, "cannot find where 'deal_table' is written in model.py; edit it by hand", so
    # the agent wrote the attribute by hand too.
    assert added.returncode == 0, added.stderr
    assert added.stdout == "model.py: added Deal.priority:str?\n"
    assert added.stderr == (
        "warning: table deal_table got no column for priority: model.py does not write its columns where a "
        'command can add to them; add FieldColumn(label="Priority", field=Deal_priority) by hand\n')
    pages, _, _ = app()
    assert _columns(pages["Deals"]) == ["Title", "Amount"]
    # The code of the warning is what works where the columns are written.
    text = (tmp_path / "model.py").read_text(encoding="utf-8")
    assert "Deal_priority = Property(" in text
    write("model.py", text.replace('    FieldColumn(label="Amount", field=Deal_amount),\n',
                                   '    FieldColumn(label="Amount", field=Deal_amount),\n'
                                   '    FieldColumn(label="Priority", field=Deal_priority),\n'))
    pages, _, _ = app()
    assert _columns(pages["Deals"]) == ["Title", "Amount", "Priority"]

def test_columns_are_put_in_the_order_asked(starter, change, besser, app):
    # Before: no command placed a column, and two runs patched model.py with a script to put one first.
    assert change("add-attribute", "Book", "isbn:str").endswith("column added to table book_table")
    assert change("order-columns", "Book", "isbn", "pages") == (
        "model.py: columns of table book_table: isbn, pages, title")
    pages, _, _ = app()
    places = [pages["Books"].index(f'"field": "{name}"') for name in ("isbn", "pages", "title")]
    assert places == sorted(places)
    refused = besser("model", "order-columns", "Book", "nope")
    assert refused.returncode == 2 and "has no column nope (it has: isbn, pages, title;" in refused.stderr


def test_a_screen_takes_its_rows_a_page_and_its_answer_says_its_title(starter, change, app):
    change("add-class", "DealLine", "quantity:int")
    # Before: "added screen DealLines at /deallines", which left a run unsure its title was taken; and no
    # option set the rows, so a run rewrote rowsPerPage in every generated page.
    line = change("add-screen", "DealLine", "--title", "Deal lines", "--rows", "10")
    assert line.startswith("model.py: added screen DealLines titled 'Deal lines' at /deallines "
                           "(table of DealLine: quantity; 10 rows a page;")
    pages, _, _ = app()
    assert '"rowsPerPage": 10' in pages["DealLines"] and '"rowsPerPage": 5' in pages["Books"]


def test_the_model_itself_is_renamed_by_its_name(starter, change, besser):
    # Before: rename took only the elements of a model, so every application built from the starter kept the
    # names Library and LibraryApp, and its API was titled "Library API".
    assert change("rename", "Library", "Shop") == (
        "model.py: renamed the model Library to Shop (the API's title and the database file follow it)")
    assert change("rename", "LibraryApp", "ShopApp") == "model.py: renamed the model LibraryApp to ShopApp"
    info = besser("info", "model.py").stdout
    assert "(DomainModel 'Shop')" in info and "(GUIModel 'ShopApp')" in info


def test_add_class_takes_the_options_of_its_screen(starter, change, besser):
    # Before: "unrecognized arguments: --title Services --route /services", and the batch the line was in
    # was lost with it (a run did the whole batch again).
    line = change("batch", "-", stdin="add-class Service name:str --screen --title Services --route /svc --rows 10\n"
                                      "add-column Book title\n")
    assert "added screen Services at /svc (table of Service: name; 10 rows a page;" in line
    # An option of the screen asks for the screen.
    assert "added screen PriceTags titled 'Price tags' at /pricetags" in change(
        "add-class", "Tag", "label:str", "--title", "Price tags")


def test_a_column_is_labelled_in_words(starter, change, app):
    # Before: "WorkEmail", and a run asked for "Work email" patched model.py with sed.
    change("add-attribute", "Author", "workEmail:str")
    pages, _, _ = app()
    assert '"label": "Work email"' in pages["Authors"] and "WorkEmail" not in pages["Authors"]
    assert change("rename", "Author.workEmail", "homePhone").endswith(
        "column Work email -> Home phone in table author_table")


def test_a_label_an_earlier_version_derived_follows_a_rename(starter, change):
    # A file written before labels were words holds "WorkEmail": the column still follows its attribute.
    change("add-attribute", "Author", "workEmail:str")
    text = starter.read_text(encoding="utf-8")
    assert 'label="Work email"' in text
    starter.write_text(text.replace('label="Work email"', 'label="WorkEmail"'), encoding="utf-8")
    assert change("rename", "Author.workEmail", "homePhone").endswith(
        "column WorkEmail -> Home phone in table author_table")


def test_rows_alone_change_the_table_of_a_screen_that_exists(starter, change, besser, app):
    # Before: "screen Books shows Book already", and a run that thought of the rows after making its screens
    # set them with sed in model.py.
    assert change("add-screen", "Book", "--rows", "10") == "model.py: table book_table now shows 10 rows a page"
    assert change("add-screen", "Book", "--rows", "25") == "model.py: table book_table now shows 25 rows a page"
    pages, _, _ = app()
    assert '"rowsPerPage": 25' in pages["Books"] and '"rowsPerPage": 5' in pages["Authors"]
    refused = besser("model", "add-screen", "Book", "--title", "Novels", "--rows", "10")
    assert refused.returncode == 2 and "screen Books shows Book already (--rows alone changes" in refused.stderr


def test_a_read_only_attribute_is_set_by_the_server_only(starter, change, besser, write, tmp_path):
    # Why: "a booking is created as PENDING whatever the client sends". A default alone fills an omitted
    # value but takes a sent one; read-only leaves the attribute out of the request bodies.
    change("set-enum", "Status", "PENDING", "DONE")
    assert change("add-attribute", "Author", "status:Status=PENDING", "--read-only") == (
        "model.py: added Author.status:Status=PENDING (read-only); column added to table author_table")
    assert "is_read_only=True" in (tmp_path / "model.py").read_text(encoding="utf-8")
    assert "status:Status='PENDING' (read-only)" in besser("info", "model.py").stdout


def test_a_rule_on_a_read_only_attribute_does_not_stop_the_backend(starter, change, besser, tmp_path):
    # Before: the rule became a validator of a field the request schema does not have, and the generated
    # app did not import (one attribute) or raised on every POST (two attributes), while apply said OK.
    change("add-attribute", "Book", "copies:int=1", "--read-only")
    assert change("add-constraint", "Book", "self.copies >= 0", "--name", "copies_positive").endswith(
        "a generated backend does not enforce this one: write the rule in extensions.py")
    change("add-constraint", "Book", "self.pages >= self.copies", "--name", "pages_copies")
    out = tmp_path / "out"
    assert besser("generate", "backend", "model.py", "-o", str(out)).returncode == 0
    schemas = (out / "pydantic_classes.py").read_text(encoding="utf-8")
    compile(schemas, "pydantic_classes.py", "exec")
    code = [line for line in schemas.splitlines() if not line.lstrip().startswith("#")]
    assert not any("field_validator('copies')" in line or "self.copies" in line for line in code)
    assert schemas.count("it reads 'copies', which the server sets") == 2


def test_a_rule_checked_at_commit_is_said_to_be_enforced(starter, change):
    # Before: "does not enforce this one: write the rule in extensions.py", for a rule database.py checks.
    assert change("add-constraint", "Book", "self.authors->size() >= 2", "--name", "two_authors").endswith(
        "on Book; a generated backend enforces it when a change is committed")


def test_a_read_only_attribute_is_out_of_the_request_schemas_and_survives_editor_json(starter, change, besser, tmp_path):
    # Before: 'besser convert' to editor JSON and back dropped the flag, so the attribute became the
    # client's to set again, with no warning.
    change("add-attribute", "Book", "copies:int=1", "--read-only")
    out = tmp_path / "out"
    assert besser("generate", "backend", "model.py", "-o", str(out)).returncode == 0
    schemas = (out / "pydantic_classes.py").read_text(encoding="utf-8")
    create = schemas[schemas.index("class BookCreate("):].split("\nclass ")[0]
    assert "copies" not in create and "pages: int" in create
    attributes = besser("info", "model.py", "--json").json["models"][0]["classes"]
    book = next(entry for entry in attributes if entry["name"] == "Book")
    assert {"name": "copies", "type": "int", "optional": False, "default": 1, "derived": False,
            "read_only": True} in book["attributes"]
    assert besser("convert", "model.py", "-o", "model.json").returncode == 0
    assert "copies:int=1 (read-only)" in besser("info", "model.json").stdout


# ── removing what add-page, add-card, add-chart and add-link added ──────────


@pytest.fixture
def overview(starter, change):
    """The starter with a menu and a page at /home: two cards, a chart and a link."""
    change("batch", stdin="add-menu\n"
                          "add-page Overview --route /home\n"
                          "add-card /home Books count:Book\n"
                          "add-card /home Pages sum:Book.pages\n"
                          "add-chart /home 'By title' count:Book --by title\n"
                          "add-link /home Export http://localhost:8000/book/export/\n")
    return starter


def test_a_card_a_chart_and_a_link_are_removed_from_their_page(overview, change, besser, app):
    # Before: no command removed one ("'remove-card' is not an operation"): a session that added a card it
    # could not keep ran 'git checkout model.py' 23 times, another read and hand-edited the model.
    assert change("remove-card", "/home", "Pages") == "model.py: removed card 'Pages' from screen Overview"
    assert change("remove-chart", "Overview", "By title") == "model.py: removed chart 'By title' from screen Overview"
    assert change("remove-link", "overview", "Export") == "model.py: removed link 'Export' from screen Overview"
    assert "    screen Overview, /home: card 'Books' (count:Book); menu\n" in besser("info", "model.py").stdout
    text = overview.read_text(encoding="utf-8")
    assert "by_title" not in text and "book/export" not in text and "book_pages" in text  # the attribute stays
    page = app()[0]["Overview"]
    assert 'id="books"' in page and 'id="pages"' not in page and 'id="by_title"' not in page

    # The last card leaves its row empty, and a card added again goes in it: a card is changed this way.
    assert change("remove-card", "/home", "books") == "model.py: removed card 'Books' from screen Overview"
    assert "    screen Overview, /home: menu\n" in besser("info", "model.py").stdout
    assert change("add-card", "/home", "Books", "count:Book", "--where", "pages > 100").startswith(
        "model.py: added card 'Books' to screen Overview (count of Book where pages > 100)")
    page = app()[0]["Overview"]
    assert page.index('id="overview_heading"') < page.index('id="books"') and '"filter_expression": "pages > 100"' in page


@pytest.mark.parametrize("arguments, said", [
    (("remove-card", "/home", "Paid"), "screen Overview has no card titled 'Paid' (its cards: 'Books', 'Pages')"),
    (("remove-chart", "/home", "Books"), "screen Overview has no chart titled 'Books' (its charts: 'By title')"),
    (("remove-link", "Books", "Export"), "screen Books has no link titled 'Export' (its links: none)"),
    (("remove-card", "/nowhere", "Books"), "LibraryApp has no screen '/nowhere'"),
    (("remove-page", "/nowhere"), "LibraryApp has no screen '/nowhere'"),
])
def test_what_a_page_does_not_show_is_not_removed(overview, besser, arguments, said):
    before = overview.read_text(encoding="utf-8")
    refused = besser("model", *arguments)
    assert refused.returncode == 2 and said in refused.stderr, refused.stderr
    assert overview.read_text(encoding="utf-8") == before


def test_a_page_is_removed_with_what_it_shows_and_its_link_in_the_menu(overview, change, besser, app):
    assert change("remove-page", "/home") == "model.py: removed page Overview (/home) with 2 cards, 1 chart, 1 link"
    text = overview.read_text(encoding="utf-8")
    assert "overview" not in text.lower() and "by_title" not in text and "book_pages" in text
    info = besser("info", "model.py").stdout
    assert "Overview" not in info and "2 screens" in info
    pages, routes, _ = app()
    assert "Overview" not in pages and "/home" not in routes
    assert _links(pages["Books"]) == [("/Authors", "Authors"), ("/Books", "Books")]

    # The page of a class goes the same way, and the class stays; the main page is another one then.
    assert change("remove-page", "Authors") == (
        "model.py: removed page Authors (/Authors) with table author_table (class Author keeps no page: "
        "add-screen Author); Books is the main page now (set-main SCREEN chooses another)")
    assert "class Author: name:str, email:str" in besser("info", "model.py").stdout
    pages, routes, _ = app()
    assert list(pages) == ["Books"] and '<Navigate to="/Books" replace />' in routes
    refused = besser("model", "remove-page", "Books")
    assert refused.returncode == 2
    assert "Books is the only screen of LibraryApp: add another page first" in refused.stderr


def test_a_page_opened_by_a_button_is_removed_with_its_button(starter, change, app):
    # Without a menu, the main page opens each page with a button.
    change("add-page", "Overview", "--route", "/home")
    change("add-card", "/home", "Books", "count:Book")
    assert change("remove-page", "Overview") == "model.py: removed page Overview (/home) with 1 card, button to_overview"
    assert "overview" not in starter.read_text(encoding="utf-8").lower()
    pages, _, _ = app()
    assert sorted(pages) == ["Authors", "Books"] and "Overview" not in pages["Authors"]


def test_removing_an_attribute_removes_the_cards_and_charts_that_show_it(overview, change, besser, app):
    change("add-card", "/home", "Long books", "count:Book", "--where", "pages > 300")
    # Before: "Book.pages is still used on line 88 of model.py: change those lines first", and no command
    # changed those lines; a card that only filtered on the attribute stayed, filtering on nothing.
    assert change("remove", "Book.pages") == (
        "model.py: removed Book.pages; its column from table book_table; "
        "and card 'Long books', card 'Pages' of screen Overview")
    assert change("remove", "Book.title") == (
        "model.py: removed Book.title; its column from table book_table; and chart 'By title' of screen Overview")
    assert "    screen Overview, /home: card 'Books' (count:Book); link 'Export'" in besser("info", "model.py").stdout
    page = app()[0]["Overview"]
    assert 'id="books"' in page and "pages" not in page and "by_title" not in page


def test_removing_a_class_removes_the_cards_and_charts_of_it(overview, change, besser, app):
    change("add-card", "/home", "Authors", "count:Author")
    # Before: "'Book' is still used on lines 88, 101 of model.py: change those lines first".
    line = change("remove", "Book")
    assert line.startswith("model.py: removed Book and association book_authors; and table book_table, screen Books")
    assert line.endswith("; and chart 'By title', card 'Books', card 'Pages' of screen Overview")
    info = besser("info", "model.py").stdout
    assert ("    screen Overview, /home: card 'Authors' (count:Author); "
            "link 'Export' (http://localhost:8000/book/export/); menu\n") in info
    assert 'id="authors"' in app()[0]["Overview"]


def test_removing_a_class_names_all_that_goes_with_its_screen(starter, change, besser, app):
    change("batch", stdin="add-card Books Writers count:Author\n"
                          "add-chart Books 'By name' count:Author --by name\n"
                          "add-link Books Help https://example.org/help\n")
    text = starter.read_text(encoding="utf-8").replace(
        'content="Books"), book_table', 'content="Books"), Text(name="intro", content="All we lend"), book_table')
    starter.write_text(text, encoding="utf-8")
    # Before: "...; and table book_table, screen Books, button to_books" and no word on the rest.
    assert change("remove", "Book") == (
        "model.py: removed Book and association book_authors; and table book_table, screen Books, chart 'By name', "
        "link 'Help', text intro, card 'Writers', button to_books")
    assert "Writers" not in starter.read_text(encoding="utf-8")
    assert besser("validate", "model.py").returncode == 0 and list(app()[0]) == ["Authors"]


@pytest.mark.parametrize("removal, answer", [
    (("remove-page", "Books"),
     "removed page Books (/Books) with 1 link, table book_table, button to_books (class Book keeps no page: "
     "add-screen Book); and link 'All books', link 'By title' of screen Home"),
    (("remove", "Book"),
     "removed Book and association book_authors; and table book_table, screen Books, link 'Top', button to_books; "
     "and card 'Pages', link 'All books', link 'By title' of screen Home"),
])
def test_the_links_to_a_removed_page_go_and_are_named(starter, change, besser, app, removal, answer):
    change("batch", stdin="add-page Home --route /home\n"
                          "add-link /home 'All books' /Books\n"
                          "add-link /home 'By title' /books/?sort=title\n"  # the router ignores case and the last slash
                          "add-link /home Shop https://example.org/Books\n"
                          "add-link /home Other /booksellers\n"
                          "add-link Books Top /books#top\n"
                          + ("add-card /home Pages sum:Book.pages\n" if removal[0] == "remove" else ""))
    # Before: the links stayed, to a page that is no more.
    assert change(*removal) == f"model.py: {answer}"
    info = besser("info", "model.py").stdout
    assert "'All books'" not in info and "'By title'" not in info
    page = app()[0]["Home"]
    assert "https://example.org/Books" in page and '"/booksellers"' in page and "/books/" not in page.lower()


def test_a_menu_item_to_a_removed_page_goes_however_its_address_is_written(starter, change, app):
    change("add-menu")
    text = starter.read_text(encoding="utf-8")
    assert 'url="/Books"' in text
    starter.write_text(text.replace('url="/Books"', 'url="/books/"'), encoding="utf-8")
    change("remove-page", "Books")
    assert _links(app()[0]["Authors"]) == [("/Authors", "Authors")]


def test_a_menu_written_in_its_screen_loses_the_removed_page_too(starter, change, app):
    with starter.open("a", encoding="utf-8") as model:
        model.write('from besser.BUML.metamodel.gui import Menu, MenuItem\n'
                    'author_screen.view_elements.add(Menu(name="top", description="Top", menuItems={\n'
                    '    MenuItem(label="Books", url="/Books"), MenuItem(label="Authors", url="/Authors")}))\n')
    change("remove-page", "Books")
    assert _links(app()[0]["Authors"]) == [("/Authors", "Authors")]


# Cards, a link and a second screen written inside their sets, with no variable of their own.
INLINE_CARDS = '''\
from besser.BUML.metamodel.gui import (
    DataAggregation, DataBinding, FieldColumn, GUIModel, Link, MetricCard, Module, Screen, Table,
)
from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType

customer_name = Property(name="name", type=StringType)
customer_age = Property(name="age", type=IntegerType)
customer = Class(name="Customer", attributes={customer_name, customer_age})

everyone = Table(name="everyone", title="Customers", data_binding=DataBinding(domain_concept=customer), columns=[
    FieldColumn(label="Name", field=customer_name),
])
shop_gui = GUIModel(name="ShopApp", package="shop", versionCode="1", versionName="1.0", description="A shop", modules={
    Module(name="home", screens={
        Screen(name="Home", description="Home", is_main_page=True, view_elements={
            MetricCard(name="ages", metric_title="Ages", data_binding=DataBinding(
                domain_concept=customer, data_field=customer_age, aggregation=DataAggregation.SUM)),
            Link(name="docs", description="Docs", label="Docs", url="/docs"),
            everyone,
        }),
        Screen(name="Stats", description="Stats", route_path="/stats", view_elements={
            MetricCard(name="count", metric_title="Customers", data_binding=DataBinding(
                domain_concept=customer, aggregation=DataAggregation.COUNT)),
        }),
    }),
})
shop = DomainModel(name="Shop", types={customer})
'''


def test_what_a_hand_written_page_shows_is_removed_where_it_is_written(write, change, besser, tmp_path):
    write("model.py", INLINE_CARDS)
    assert change("remove-link", "Home", "Docs") == "model.py: removed link 'Docs' from screen Home"
    assert change("remove", "Customer.age") == "model.py: removed Customer.age; and card 'Ages' of screen Home"
    assert change("remove-page", "/stats") == "model.py: removed page Stats (/stats) with 1 card"
    text = (tmp_path / "model.py").read_text(encoding="utf-8")
    # The lines of what went are gone, with the names nothing uses any more; the rest is as written.
    for gone in ("MetricCard", "Link", "DataAggregation", "customer_age", "IntegerType", "Stats"):
        assert gone not in text, gone
    assert ('        Screen(name="Home", description="Home", is_main_page=True, view_elements={\n'
            '            everyone,\n        }),\n    }),\n})\n') in text
    assert besser("validate", "model.py").returncode == 0


def test_the_page_of_an_abstract_class_has_no_button_to_add_one(starter, change, app):
    """Before: its table had an Add button, and the backend, which creates no object of an abstract class,
    answered it 405. The page lists, edits and deletes the objects of the subclasses."""
    line = change("add-class", "Item", "name:str", "--abstract", "--screen")
    assert "(table of Item: name; no button to add one, as Item is abstract; " in line
    change("add-class", "Disk", "tracks:int", "--parent", "Item", "--screen")

    pages, _, out = app()

    assert '"canCreate": false' in pages["Items"] and "canCreate" not in pages["Disks"] + pages["Books"]
    assert '"actionButtons": true' in pages["Items"]
    table = (out / "frontend/src/components/table/TableComponent.tsx").read_text(encoding="utf-8")
    assert "{resolvedOptions.actionButtons && resolvedOptions.canCreate && <button" in table
    routes = (out / "backend/routers/item.py").read_text(encoding="utf-8")
    assert '@router.post("/item/"' not in routes and '@router.put("/item/{item_id}/"' in routes


def test_a_rename_follows_into_the_filters_of_cards_and_charts(starter, change, besser, app):
    change("batch", stdin="set-enum Genre NOVEL ESSAY\n"
                          "add-attribute Book genre:Genre lent:bool\n"
                          "add-page Overview --route /home\n"
                          "add-card /home Long count:Book --where 'pages > 100 and genre == NOVEL'\n"
                          "add-chart /home 'By genre' sum:Book.pages --by genre --where 'lent == false'\n"
                          "add-card /home Others count:Author --where 'name != pages'\n")
    # Before: the filter kept the old name as text ("pages > 100" on a class without pages), and the
    # generated page counted nothing, without a word from the command or from validate.
    assert change("rename", "Book.pages", "sheets") == (
        "model.py: renamed Book.pages to Book.sheets; column Pages -> Sheets in table book_table; "
        "filter of card 'Long' follows")
    # A filter is a reference, not a title: it follows with --keep-pages too.
    assert change("rename", "Book.lent", "loaned", "--keep-pages") == (
        "model.py: renamed Book.lent to Book.loaned; filter of chart 'By genre' follows")
    # A literal a filter compares to, and the class the cards count.
    assert change("rename", "Genre.NOVEL", "FICTION").endswith("; filter of card 'Long' follows")
    assert "filter" not in change("rename", "Book", "Volume")
    info = besser("info", "model.py").stdout
    assert "card 'Long' (count:Volume where sheets > 100 and genre == 'FICTION')" in info
    assert "bar chart 'By genre' (sum:Volume.sheets by genre where loaned == false)" in info
    # Another class's filter that only holds the word stays as it is.
    assert "card 'Others' (count:Author where name != 'pages')" in info
    page = app()[0]["Overview"]
    assert '"filter_expression": "sheets > 100 and genre == \'FICTION\'"' in page
    assert '"filter_expression": "loaned == false"' in page and '"entity": "Volume"' in page


def test_a_literal_a_filter_compares_to_is_not_removed(starter, change, besser):
    """The card then kept no object ("genre == 'NOVEL'" of a Genre without NOVEL), and no command said so."""
    change("batch", stdin="set-enum Genre NOVEL ESSAY\n"
                          "set-enum Mood NOVEL CALM\n"
                          "add-attribute Book genre:Genre mood:Mood pages2:int\n"
                          "add-page Overview --route /home\n"
                          "add-card /home Long count:Book --where 'pages > 100 and genre == NOVEL'\n"
                          "add-chart Books 'Others' count:Book --by mood --where 'genre != ESSAY'\n")
    before = starter.read_text(encoding="utf-8")
    for literal, left, user in (("NOVEL", "ESSAY", "card 'Long' of screen Overview"),
                                ("ESSAY", "NOVEL", "chart 'Others' of screen Books")):
        for arguments in (("remove", f"Genre.{literal}"), ("set-enum", "Genre", left)):
            refused = besser("model", *arguments)
            assert refused.returncode == 2, refused.stdout
            assert f"the filter of {user} compares to Genre.{literal}: change it first" in refused.stderr
    assert starter.read_text(encoding="utf-8") == before
    # The literal of that name in another enumeration, and one no filter names, go.
    change("remove", "Mood.NOVEL")
    change("set-enum", "Genre", "NOVEL", "ESSAY", "POEM")
    change("remove", "Genre.POEM")
    change("remove-card", "/home", "Long")
    change("remove", "Genre.NOVEL")


# Filters as the web editor writes them: in the series of a chart, in any spelling the pages read, and on a table.
SERIES = '''\
from besser.BUML.metamodel.gui import BarChart, DataBinding, FieldColumn, GUIModel, Module, Screen, Series, Table
from besser.BUML.metamodel.structural import Class, DomainModel, Enumeration, EnumerationLiteral, Property, StringType

stage = Enumeration(name="Stage", literals={EnumerationLiteral(name="WON"), EnumerationLiteral(name="LOST")})
deal_stage = Property(name="stage", type=stage)
deal_note = Property(name="note", type=StringType)
deal = Class(name="Deal", attributes={deal_stage, deal_note})
sales = DomainModel(name="Sales", types={deal, stage})
won_binding = DataBinding(domain_concept=deal, label_field=deal_stage, filter_expression="stage=WON")
chart = BarChart(name="won", title="Won", series=[
    Series(name="won", label="Won", styling=None, data_binding=won_binding),
    Series(name="open", label="Open", styling=None, data_binding=DataBinding(
        domain_concept=deal, label_field=deal_stage, filter_expression="note != 'WON', stage != 'WON'")),
])
deals = Table(name="deals", title="Deals", columns=[FieldColumn(label="Stage", field=deal_stage)],
              data_binding=DataBinding(domain_concept=deal, filter_expression="stage=WON"))
gui = GUIModel(name="App", package="", versionCode="1", versionName="1", description="", modules={
    Module(name="main", screens={Screen(name="Home", description="", is_main_page=True, view_elements={chart, deals})})})
'''


@pytest.fixture(params=["written", "converted"])
def series(request, besser, tmp_path):
    """The model of SERIES, as written by hand and as the editor's export is converted to a ``.py`` file."""
    path = tmp_path / "model.py"
    path.write_text(SERIES, encoding="utf-8")
    if request.param == "converted":
        assert besser("convert", "model.py", "-o", "model.json").returncode == 0
        assert besser("convert", "model.json", "-o", "model.py").returncode == 0
    return path


def test_a_literal_the_filter_of_a_series_or_table_compares_to_is_not_removed(besser, series):
    refused = besser("model", "remove", "Stage.WON")

    assert refused.returncode == 2, refused.stdout
    assert "the filter of chart 'Won' of screen Home, table " in refused.stderr.replace("home", "Home")
    assert "compares to Stage.WON: change it first" in refused.stderr
    assert besser("model", "remove", "Stage.LOST").returncode == 0


def test_a_rename_follows_into_the_filters_of_a_series_and_a_table(change, series):
    """Before: a renamed literal or attribute left them comparing to the old name, so the chart was empty."""
    for arguments in (("Stage.WON", "CLOSED"), ("Deal.stage", "phase")):
        line = change("rename", *arguments)
        assert "chart 'Won'" in line and "table " in line and line.endswith(" follow"), line
    text = series.read_text(encoding="utf-8").replace("\\'", "'")
    assert re.findall(r'filter_expression="(.*?)"', text).count("phase=CLOSED") == 2
    # A text attribute compared to the same word, and the spelling, stay.
    assert "note != 'WON', phase != 'CLOSED'" in text


def test_a_chart_whose_series_filters_on_a_removed_attribute_goes(change, series):
    assert "chart 'Won'" in change("remove", "Deal.note")


@pytest.mark.parametrize("arguments, said", [
    (("add-page", "Sales", "overview", "--route", "/home"),
     "unrecognized arguments: overview; a title of several words is quoted: add-page 'Sales overview' (see"),
    (("add-screen", "Book", "--title", "Our", "fine", "books"),
     "unrecognized arguments: fine books; a title of several words is quoted: --title 'Our fine books' (see"),
    (("add-card", "Books", "Number", "of", "books", "count:Book", "--where", "pages > 100"),
     "unrecognized arguments: books count:Book; a title of several words is quoted: "
     "add-card Books 'Number of books' count:Book (see"),
    (("add-link", "Books", "Export", "them", "/export"),
     "unrecognized arguments: /export; a label of several words is quoted: add-link Books 'Export them' /export (see"),
    (("add-column", "Book", "author.name", "--label", "Written", "by"),
     "unrecognized arguments: by; a label of several words is quoted: --label 'Written by' (see"),
    # Not the rest of a title: an option the operation does not have, a word too many where no title is.
    (("add-page", "Sales", "--home"), "unrecognized arguments: --home (see"),
    (("add-menu", "Sales"), "unrecognized arguments: Sales (see"),
])
def test_a_title_written_without_quotes_is_shown_quoted(starter, besser, arguments, said):
    # Before: "unrecognized arguments: overview", which a session read as "a title is one word": it wrote
    # Sales_overview, and its page was headed so.
    before = starter.read_text(encoding="utf-8")
    refused = besser("model", *arguments)
    assert refused.returncode == 2, refused.stderr
    if os.name == "nt":
        said = said.replace("'", '"')  # the quotes of its shells
    assert refused.stderr.startswith(f"error: {said} 'besser model {arguments[0]} --help')"), refused.stderr
    # A line of a batch is answered the same way.
    line = " ".join(f"'{word}'" if " " in word else word for word in arguments)
    refused = besser("model", "batch", "-", stdin=f"add-menu\n{line}\n")
    assert refused.returncode == 2
    assert refused.stderr.startswith(f"error: -: line 2: {said} 'besser model {arguments[0]} --help')"), refused.stderr
    assert starter.read_text(encoding="utf-8") == before


def test_a_title_is_changed_in_place_and_the_name_and_route_stay(starter, change, besser, app):
    # Before: no command changed a title. rename answered "'Sales board' is not a name", add-page with the
    # page's route "is at /home already: give another --route", add-screen "shows Book already".
    change("batch", stdin="add-menu\nadd-page 'Sales overview' --route /home\n")
    assert change("set-title", "/home", "Sales board") == (
        "model.py: set the title of screen SalesOverview to 'Sales board' (was 'Sales overview'; its heading, "
        "menu link follow; its name and route /home stay)")
    text = starter.read_text(encoding="utf-8")
    assert "Sales overview" not in text and 'name="SalesOverview", component_id="SalesOverview"' in text
    # The screen of a class, named by its title: its table is titled after it too. In a batch as well.
    assert change("batch", stdin="set-title books 'Our books'\n") == (
        "model.py: set the title of screen Books to 'Our books' (was 'Books'; its heading, table book_table, "
        "menu link follow; its name and route /Books stay)")
    pages, routes, _ = app()
    assert '<Route path="/home"' in routes and '<Route path="/Books"' in routes
    assert ("/home", "Sales board") in _links(pages["Authors"]) and ("/Books", "Our books") in _links(pages["Authors"])
    assert "Sales board" in pages["SalesBoard"] and "Sales overview" not in pages["SalesBoard"]
    assert "Our books" in pages["OurBooks"]
    # The same title again changes nothing, and does not undo a batch.
    assert change("set-title", "SalesOverview", "Sales board") == (
        "model.py: screen SalesOverview is titled 'Sales board' already (no change)")

    def refused(*args):
        result = besser("model", *args)
        assert result.returncode == 2
        return result.stderr

    # The page file is named after the title: one that another screen has (but for case) is refused.
    assert "screen Books of LibraryApp is titled 'Our books' already: give another title" in refused(
        "set-title", "/home", "our Books")
    assert "LibraryApp has no screen '/nowhere'" in refused("set-title", "/nowhere", "Sales")
    # The two refusals a session met when it wanted another title name the command.
    assert ("screen SalesOverview of LibraryApp is at /home already: give another --route (set-title /home "
            "'Sales figures' changes its title)") in refused("add-page", "Sales figures", "--route", "/home")
    assert "screen Books shows Book already (set-title Books 'Book list' changes its title)" in refused(
        "add-screen", "Book", "--title", "Book list")
    assert "  set-title        change a screen's title in place (its name and route stay): SCREEN TITLE" in besser(
        "model", "--help").stdout


def test_a_title_is_changed_on_a_page_opened_by_a_button_and_on_a_hand_written_one(starter, change, write):
    # Without a menu the main page opens the page with a button, labelled with its title.
    change("add-class", "Tag", "label:str", "--screen")
    assert change("set-title", "Tags", "Price tags") == (
        "model.py: set the title of screen Tags to 'Price tags' (was 'Tags'; its heading, table tag_table, "
        "button to_tags follow; its name and route /tags stay)")
    text = starter.read_text(encoding="utf-8")
    assert 'description="Go to the price tags", label="Price tags"' in text and '"Tags"' in text
    # A screen written inside its module, without a variable.
    write("model.py", HAND_WRITTEN)
    assert change("set-title", "Home", "Welcome") == (
        "model.py: set the title of screen Home to 'Welcome' (was 'Home'; its name and route /Home stay)")
    assert 'Screen(name="Home", description="Welcome", is_main_page=True' in (starter.read_text(encoding="utf-8"))


def test_set_main_makes_an_existing_screen_the_main_page(starter, change, besser, app):
    # Before: no command made a screen that exists the main page ("invalid choice: 'set-main'"); add-page
    # --main made a new one only.
    change("add-menu")
    assert change("set-main", "Books") == "model.py: screen Books is the main page now (was Authors)"
    text = starter.read_text(encoding="utf-8")
    assert text.count("is_main_page=True") == 1 and text.count("is_main_page=False") == 1
    pages, routes, _ = app()
    assert '<Route path="/" element={<Navigate to="/Books" replace />} />' in routes
    assert sorted(pages) == ["Authors", "Books"]
    # Named by its route or its title too, whatever the case, as for set-title.
    assert change("set-main", "/authors") == "model.py: screen Authors is the main page now (was Books)"
    change("add-page", "Sales overview", "--route", "/sales")
    assert change("set-main", "sales overview") == "model.py: screen SalesOverview is the main page now (was Authors)"
    _, routes, _ = app()
    assert '<Route path="/" element={<Navigate to="/sales" replace />} />' in routes
    refused = besser("model", "set-main", "/nowhere")
    assert refused.returncode == 2 and "LibraryApp has no screen '/nowhere'" in refused.stderr
    assert "  set-main         make a screen the main page, in place of the one that was: SCREEN" in besser(
        "model", "--help").stdout


def test_set_main_on_the_main_page_changes_nothing(starter, change):
    before = starter.read_text(encoding="utf-8")
    assert change("set-main", "Authors") == "model.py: screen Authors is the main page already (no change)"
    assert starter.read_text(encoding="utf-8") == before


def test_set_main_without_a_menu_gives_the_screen_a_button_to_the_others(starter, change, app):
    # The generated app navigates with buttons when there is no menu: the new main page opens the others.
    change("add-page", "Sales overview", "--route", "/sales")
    assert change("set-main", "Books") == (
        "model.py: screen Books is the main page now (was Authors), with a button to Authors, SalesOverview")
    pages, routes, _ = app()
    assert '<Route path="/" element={<Navigate to="/Books" replace />} />' in routes
    assert 'navigate("/Authors")' in pages["Books"] and 'navigate("/sales")' in pages["Books"]
    # Back and forth: the buttons are there already.
    assert change("set-main", "Authors") == "model.py: screen Authors is the main page now (was Books)"
    assert change("set-main", "Books") == "model.py: screen Books is the main page now (was Authors)"


def test_set_main_on_screens_written_inline(write, change, app, tmp_path):
    write("model.py", HAND_WRITTEN)
    assert change("set-main", "Customers") == "model.py: screen Customers is the main page now (was Home)"
    text = (tmp_path / "model.py").read_text(encoding="utf-8")
    assert 'Screen(name="Home", description="Home", is_main_page=False' in text
    assert re.search(r'description="Customers",\s+view_elements=\{everyone\},\s+is_main_page=True\)', text)
    _, routes, _ = app()
    assert '<Route path="/" element={<Navigate to="/Customers" replace />} />' in routes


def test_add_page_main_on_a_route_that_a_screen_has_names_set_main(starter, besser):
    # Before: "is at /Books already: give another --route (set-title /Books 'Catalogue' changes its title)",
    # which a session answered with add-page again, some 150 times: the screen was to be the main page.
    before = starter.read_text(encoding="utf-8")

    def refused(*args):
        result = besser("model", *args)
        assert result.returncode == 2
        return result.stderr

    assert ("screen Books of LibraryApp is at /Books already: give another --route (set-title /Books "
            "'Catalogue' changes its title; set-main Books makes it the main page)") in refused(
        "add-page", "Catalogue", "--route", "/Books", "--main")
    assert ("LibraryApp has a screen named 'Books' already: give another --title (set-main Books makes it the "
            "main page)") in refused("add-page", "Books", "--main")
    # Not for the screen that is the main page, nor without --main.
    assert refused("add-page", "Writers", "--route", "/Authors", "--main").startswith(
        "error: add-page Writers --route /Authors --main: screen Authors of LibraryApp is at /Authors already: give "
        "another --route (set-title /Authors 'Writers' changes its title) (")
    assert "set-main" not in refused("add-page", "Catalogue", "--route", "/Books")
    assert starter.read_text(encoding="utf-8") == before


def test_removing_the_main_page_names_set_main(starter, change):
    # Before: "...; Authors is the main page now", and no word on how another screen becomes it.
    change("batch", stdin="add-menu\nadd-page 'Sales overview' --route /sales --main\n")
    assert change("remove-page", "SalesOverview") == (
        "model.py: removed page SalesOverview (/sales); Authors is the main page now (set-main SCREEN chooses "
        "another)")
    # A page that is not the main page goes without it.
    change("add-page", "Sales overview", "--route", "/sales")
    assert change("remove-page", "/sales") == "model.py: removed page SalesOverview (/sales)"


def test_batch_accepts_set_main(starter, change, app):
    assert change("batch", stdin="add-menu\nadd-page 'Sales overview' --route /sales\nset-main /sales\n"
                                 "set-main SalesOverview\n") == (
        "model.py: added menu menu to Authors, Books; it replaces the button to Books; added page SalesOverview "
        "at /sales (in menu menu); screen SalesOverview is the main page now (was Authors); screen SalesOverview "
        "is the main page already (no change)")
    _, routes, _ = app()
    assert '<Route path="/" element={<Navigate to="/sales" replace />} />' in routes


def test_the_main_page_and_the_menu_survive_the_editor_and_back(starter, change, besser):
    """The editor opens a project on its first page. Before: that was the first screen by name, and each page's
    menu took the id of another ("left without one"), so a page added later got a button in place of a link."""
    change("add-menu")
    change("add-page", "Overview", "--route", "/home", "--main")
    for source, target in (("model.py", "model.json"), ("model.json", "back.py"), ("back.py", "again.json")):
        converted = besser("convert", source, "-o", target)
        assert converted.returncode == 0 and "editor id" not in converted.stderr, converted.stderr
        assert "screen Overview (main page), /home" in besser("info", target).stdout, target
    pages = json.loads((starter.parent / "model.json").read_text(encoding="utf-8"))[
        "project"]["diagrams"]["GUINoCodeDiagram"][0]["model"]["pages"]
    assert [page["name"] for page in pages] == ["Overview", "Authors", "Books"]

    line = change("-f", "back.py", "add-class", "Item", "sku:str", "--screen")
    assert line.endswith("added screen Items at /items (table of Item: sku; in menu menu)")
    assert (starter.parent / "back.py").read_text(encoding="utf-8").count('MenuItem(label="Items", url="/items")') == 3
    assert "links the screens of LibraryApp already (no change)" in change("-f", "back.py", "add-menu")


def test_a_rename_is_followed_by_a_gui_converted_from_the_editor(starter, change, besser):
    """Such a file binds its tables to the classes by name. Before: the renamed class's table showed nothing
    ("unbound table"), and its page kept the route /Books that the answer said had changed."""
    change("add-menu")
    for source, target in (("model.py", "model.json"), ("model.json", "back.py")):
        assert besser("convert", source, "-o", target).returncode == 0
    change("-f", "back.py", "batch", "-", stdin="rename Book Tome\nrename Tome.title heading\n")
    info = besser("info", "back.py").stdout
    assert "screen Tomes, /Tomes: Tome table book_table (heading, pages); menu" in info
    assert 'MenuItem(label="Tomes", url="/Tomes")' in (starter.parent / "back.py").read_text(encoding="utf-8")


def test_a_chart_groups_over_a_link_and_follows_its_renames(starter, change, besser):
    change("add-class", "Doctor", "name:str")
    change("add-class", "Visit", "cost:float")
    change("add-association", "visit_doctor", "visits:Visit[*]", "doctor:Doctor[1]")
    change("add-page", "Overview")
    assert change("add-chart", "Overview", "Visits", "count:Visit", "--by", "doctor.name").endswith(
        "(count of Visit by doctor.name)")
    for value, by, message in (
            ("count:Visit", "doctor", "write an association end that leads to one object (doctor)"),
            ("count:Doctor", "visits.cost", "Doctor.visits is [*]: a chart groups each object under one value")):
        refused = besser("model", "add-chart", "Overview", "Other", value, "--by", by)
        assert refused.returncode == 2 and message in refused.stderr
    change("rename", "Doctor.name", "label")
    change("rename", "Visit.doctor", "physician")
    assert 'label_field_path="physician.label"' in starter.read_text(encoding="utf-8")
    assert "count:Visit by physician.label" in besser("info", "model.py").stdout
    several = besser("model", "set-multiplicity", "Visit.physician", "[*]")
    assert several.returncode == 0 and "chart 'Visits' groups by physician.label" in several.stderr
    assert "chart 'Visits'" in change("remove", "Doctor.label")


def test_a_page_gets_no_button_on_the_main_page_when_told_so(starter, change, besser, app):
    said = change("add-class", "Loan", "code:str", "--no-button")  # asks for the screen, as its other options do
    change("add-class", "Member", "name:str")
    alone = change("add-screen", "Member", "--no-button")
    batch = change("batch", stdin="add-class Fine amount:float --screen --no-button\nadd-class Fee amount:float --screen\n")

    assert "added screen Loans at /loans (table of Loan: code; no button on Authors)" in said
    assert "(table of Member: name; no button on Authors)" in alone and "; no button on Authors)" in batch
    pages, routes, _ = app()
    assert [name for name in ("/loans", "/members", "/fines", "/fees") if name in routes] == \
        ["/loans", "/members", "/fines", "/fees"]
    # Only the page added without the option has its button.
    screens = {screen["name"]: screen for screen in besser("info", "model.py", "--json").json["models"][1]["screens"]}
    assert screens["Authors"]["opens"] == ["Books", "Fees"]
    # A menu made later links them all, and a page that joins it is linked with the option too.
    change("add-menu")
    change("add-class", "Shelf", "label:str", "--no-button")
    assert "Shelves" in {name for name in app()[0]} and "/shelves" in (starter.read_text(encoding="utf-8"))
    assert 'MenuItem(label="Shelves", url="/shelves")' in starter.read_text(encoding="utf-8")


INVOICES = """\
add-class Invoice number:str total:float=0 paid:bool=false --screen
add-class Customer name:str level:int=1
add-association billed "invoices:Invoice[*]" "customer:Customer[1]" --no-related
add-page Overview
add-card Overview Total sum:Invoice.total
add-card Overview Paid count:Invoice --where "paid == true"
add-chart Overview "By level" count:Invoice --by customer.level
add-column Invoice customer.level
"""


@pytest.mark.parametrize("converted", [False, True], ids=["init", "from the editor"])
def test_an_attribute_that_cards_charts_and_tables_use_is_removed_with_one_command(starter, change, besser, app,
                                                                                   tmp_path, converted):
    """A file converted from the editor defines each table column on a line of its own, and the removal stopped at that
    line: "Invoice.total is still used on line 389 of model.py: change those lines first"."""
    change("batch", stdin=INVOICES)
    if converted:
        assert besser("convert", "model.py", "-o", "editor.json").returncode == 0
        starter.unlink()
        assert besser("convert", "editor.json", "-o", "model.py").returncode == 0
        assert "invoice_table_col_1 = FieldColumn(" in starter.read_text(encoding="utf-8")

    assert change("remove", "Invoice.total").endswith(
        "removed Invoice.total; its column from table invoice_table; and card 'Total' of screen Overview")
    assert "card 'Paid'" in change("remove", "Invoice.paid")
    level = change("remove", "Customer.level")
    assert "its column from table invoice_table" in level and "chart 'By level'" in level

    text = starter.read_text(encoding="utf-8")
    assert "Customer_level" not in text and "bind_association_end(domain_model" not in text
    assert besser("validate", "model.py").stderr == ""
    pages, _, _ = app()
    assert _columns(pages["Invoices"]) == ["Number"]
