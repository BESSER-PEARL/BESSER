"""What the generated app says when the server refuses: a sentence, not ``title: Field required`` or
``Library 1 requires at least 1 library``. The answers are those of a generated backend."""
import json

import pytest

CLASSES = {"Book": [("title", "str"), ("pages", "int")]}


@pytest.fixture
def say(build_app, run_ts, ts_modules):
    app = build_app(CLASSES, {"Books": [
        {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book"}}]})
    source = ts_modules(app, "components/runtime/humanize.ts", "components/runtime/errorText.ts")

    def run(*errors):
        calls = ", ".join(f"errorText({json.dumps(error)}, {{ title: 'Name of the book' }})" for error in errors)
        return run_ts(f"{source}\nconsole.log(JSON.stringify([{calls}]));")

    return run


def _refused(status, detail):
    """What axios throws for an answer of the backend."""
    return {"isAxiosError": True, "response": {"status": status, "data": {"detail": detail}}}


@pytest.mark.parametrize("detail, sentence", [
    ("Cannot delete Library 1: Book 2 requires at least 1 library",
     "This library cannot be deleted: a book has to keep its library."),
    ("Cannot delete Category 2: Category 3 requires at least 1 parent",
     "This category cannot be deleted: another category has to keep its parent."),
    ("Team 1 requires at least 1 players", "A team has to keep its players."),
    ("Cannot delete this Booking: Reader 4 requires at least 2 events",
     "This booking cannot be deleted: a reader has to keep at least 2 events."),
    ("Cannot delete Order 1: OrderLine 3 would be deleted with it, and Invoice 9 requires at least 1 line",
     "This order cannot be deleted: an invoice has to keep its line."),
    ("Book 1, 2 requires a library: reassign it instead of removing it",
     "A book cannot be without its library: give it another one instead."),
    ("Library with this name already exists", "There is already a library with this name."),
    ("A OrderLine with this code exists already", "There is already an order line with this code."),
    ("Several Person records have the id 1: say which one with type=Member or type=Staff",
     "Several records have this address. Open the person from its list again."),
    ("Book 3 breaks the rule enough_pages: context Book inv enough_pages: self.pages > 10",
     'This is not allowed: "Enough pages".'),
    ("Book 3 breaks the rule Book_inv_1_1: context Book inv Book_inv_1_1: self.pages > 10", "This is not allowed."),
    ("Book 3 breaks the rule enough_pages: A book needs more than ten pages", "A book needs more than ten pages."),
    ("NOT NULL constraint failed: book.title", "This cannot be saved. Please check what you entered."),
    ("Library with ID 7 not found", "This library does not exist any more."),
    ("At least 1 Author(s) required", "Choose an author."),
    # Names of the model in other scripts and with accents
    ("Étudiant with ID 5 not found", "This étudiant does not exist any more."),
    ("Человек with ID 5 not found", "This человек does not exist any more."),
    ("Cannot delete किताब 1: लेखक 2 requires at least 1 किताब", "This किताब cannot be deleted: a लेखक has to keep its किताब."),
    ("The room is closed", "The room is closed."),
])
def test_a_refusal_is_said_in_the_words_of_the_app(say, detail, sentence):
    assert say(_refused(409, detail)) == [sentence]


def test_a_method_refuses_in_its_own_words(say):
    """"This cannot be saved" hid the reason when it had the word "constraint" in it."""
    reason = "Opening hours constraint: the desk is closed on Sunday"
    assert say(_refused(400, reason)) == [f"{reason}."]


def test_invalid_input_names_each_field_as_the_form_does(say):
    def item(field, kind, **more):
        return {"loc": ["body", *([field] if field else [])], "type": kind, "msg": "Input should be valid", **more}

    assert say(
        _refused(422, [item("title", "missing"), item("pages", "int_parsing", input="x")]),
        _refused(422, [item("pages", "greater_than_equal", input=0, ctx={"ge": 1})]),
        _refused(422, [{**item("pages", "value_error"), "msg": "Value error, pages must be >= 10"}]),
        _refused(422, [{**item(None, "value_error"), "msg": "Value error, Constraint 'long_enough' violated: x > 1"}]),
        _refused(422, [{**item("born", "date_from_datetime_parsing"), "input": "x"}]),
    ) == [
        "Name of the book: please fill this in. Pages: enter a whole number.",
        "Pages: enter 1 or more.",
        "Pages: must be at least 10.",
        'This is not allowed: "Long enough".',
        "Born: enter a date.",
    ]


@pytest.mark.parametrize("message, sentence", [
    ("pages must be > 10 and < 99", "Pages: must be more than 10 and less than 99."),
    ("pages must be yes", "Pages: must be yes."),
    ("pages must be != -1", "Pages: must be something other than -1."),
    ("A book needs more than ten pages.", "Pages: A book needs more than ten pages."),
    ("Constraint 'round_number' violated: pages must be (v % 10) == 0", 'Pages: this is not allowed: "Round number".'),
    ("Constraint violated: pages must match '^[0-9]+$'", "Pages: this is not allowed."),
])
def test_a_broken_rule_is_said_without_its_ocl(say, message, sentence):
    assert say(_refused(422, [{"loc": ["body", "pages"], "type": "value_error", "msg": f"Value error, {message}"}])) == [sentence]


def test_a_crash_shows_no_details_and_a_silent_server_is_named(say):
    api_error = {"name": "ApiError", "status": 500, "body": "Internal Server Error"}
    assert say(_refused(500, "Book.sell failed: 'NoneType' object has no attribute 'price'"), api_error,
               {"isAxiosError": True, "message": "Network Error"}, _refused(501, "Method 'sell' of Book is modeled")) == [
        "Something went wrong on the server. Please try again in a moment.",
        "Something went wrong on the server. Please try again in a moment.",
        "The server cannot be reached. Check your connection and try again.",
        "This action is not available yet.",
    ]


def test_forms_tables_and_method_buttons_say_the_same(build_app):
    app = build_app(CLASSES, {"Books": [
        {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book", "action-buttons": "true"}}]})
    for path in (("runtime", "FormBlock.tsx"), ("table", "TableComponent.tsx"), ("MethodButton.tsx",)):
        source = app.file("components", *path)
        assert "errorText(err" in source and ".data?.detail" not in source and "Network error" not in source
