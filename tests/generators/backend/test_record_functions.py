"""``check_X``, ``before_delete_X`` and ``after_change_X`` of ``extensions.py`` run by their names, on every route that
writes a record of the class X."""
import logging
import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, Enumeration, EnumerationLiteral, FloatType, Generalization, IntegerType,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.api_generator import functions_not_run, rules_without_class

EXTENSIONS = textwrap.dedent("""
    from fastapi import HTTPException
    from sql_alchemy import Status


    def check_Invoice(invoice, db):
        if invoice.status is Status.PAID and not invoice.total:
            raise HTTPException(422, "nothing to pay")
        if len(invoice.tags) > 1:
            raise HTTPException(422, "one tag at most")


    def check_Line(line, db):
        if line.amount == 13:
            raise HTTPException(422, "unlucky")


    def check_CreditLine(line, db):
        if line.amount > 0:
            raise HTTPException(422, "a credit is negative")


    def check_Order_Item(item, db):
        raise HTTPException(422, "never")


    def before_delete_Line(line, db):
        if line.amount == 7:
            raise HTTPException(409, "this line is kept")


    def after_change_Line(line, db):
        line.invoice.total = sum(other.amount for other in line.invoice.lines)


    def after_change_Invoice(invoice, db):
        invoice.changes = (invoice.changes or 0) + 1
        if invoice.customer:
            invoice.customer.spent = sum(other.total or 0 for other in invoice.customer.invoices)
""")


def _model() -> DomainModel:
    def cls(class_name, /, **types):
        return Class(class_name, {Property(name, type_, is_derived=name in ("total", "changes", "spent"))
                                  for name, type_ in types.items()})

    def link(name, one, one_type, many, many_type, near):
        return BinaryAssociation(name, {Property(one, one_type, multiplicity=Multiplicity(*near)),
                                        Property(many, many_type, multiplicity=Multiplicity(0, "*"))})

    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("PAID")})
    customer = cls("Customer", name=StringType, spent=FloatType)
    invoice = cls("Invoice", status=status, total=FloatType, changes=IntegerType)
    line, credit = cls("Line", amount=FloatType), cls("CreditLine", why=StringType)
    tag, item = cls("Tag", name=StringType), cls("Order_Item", name=StringType)
    return DomainModel("Billing", types={status, customer, invoice, line, credit, tag, item}, associations={
        link("buys", "customer", customer, "invoices", invoice, (0, 1)), link("has", "invoice", invoice, "lines", line, (1, 1)),
        link("tagged", "invoices", invoice, "tags", tag, (0, "*"))}, generalizations={Generalization(line, credit)})


START = """
    def send(method, path, body=None):
        return client.request(method, path, json=body).status_code

    def column(cls, name):
        return [record[name] for record in client.get(f"/{cls}/").json()]

    send("POST", "/customer/", {"name": "ann"})
    for _ in range(2):
        send("POST", "/invoice/", {"status": "OPEN", "customer": 1})
"""


@pytest.fixture
def run(run_generated_backend, tmp_path):
    def run_with(script, extensions=EXTENSIONS):
        (tmp_path / "extensions.py").write_text(textwrap.dedent(extensions), encoding="utf-8")
        return run_generated_backend(_model(), textwrap.dedent(START) + textwrap.dedent(script), uniform_responses=True)
    return run_with


def test_the_functions_run_on_every_route_that_writes(run):
    found = run("""
        found = []
        def step(*request):
            found.append([send(*request), column("invoice", "total"), column("customer", "spent")])
        step("POST", "/line/", {"amount": 5, "invoice": 1})
        step("POST", "/line/bulk/", [{"amount": 2, "invoice": 1}, {"amount": 7, "invoice": 2}])
        step("PUT", "/line/1/", {"amount": 6, "invoice": 1})
        step("POST", "/creditline/", {"amount": -4, "why": "x", "invoice": 1})
        step("DELETE", "/line/1/")
        step("DELETE", "/line/bulk/", [2])
        print(json.dumps([found, column("invoice", "changes")]))
    """)

    assert found == [[[200, [5, 0], [5]], [200, [7, 7], [14]], [200, [8, 7], [15]], [200, [4, 7], [11]],
                      [200, [-2, 7], [5]], [200, [-4, 7], [3]]],
                     [7, 2]]  # once per request, though the function changes its own record


def test_a_refusal_answers_with_its_text_and_leaves_nothing_behind(run):
    found = run("""
        send("POST", "/line/bulk/", [{"amount": 5, "invoice": 1}, {"amount": 7, "invoice": 1}])
        for name in "xy":
            send("POST", "/tag/", {"name": name})
        before = column("invoice", "total"), column("line", "amount")
        refused = [send("POST", "/line/", {"amount": 13, "invoice": 1}),
                   send("POST", "/line/bulk/", [{"amount": 1, "invoice": 1}, {"amount": 13, "invoice": 1}]),
                   send("PUT", "/line/1/", {"amount": 13, "invoice": 1}),
                   send("POST", "/creditline/", {"amount": 13, "why": "x", "invoice": 1}),
                   send("POST", "/creditline/", {"amount": 4, "why": "x", "invoice": 1}),
                   send("POST", "/invoice/", {"status": "PAID"}),
                   send("PUT", "/invoice/2/", {"status": "PAID"}),
                   send("PUT", "/invoice/1/", {"status": "OPEN", "customer": 1, "tags": [1, 2]}),
                   send("POST", "/order_item/", {"name": "a"}),
                   send("DELETE", "/line/2/"), send("DELETE", "/line/bulk/", [1, 2])]
        allowed = [send("PUT", "/invoice/1/", {"status": "PAID", "customer": 1, "tags": [1]})]
        refused.append(send("POST", "/invoice/1/tags/2/"))
        print(json.dumps([refused, allowed, client.delete("/line/2/").json()["detail"],
                          before == (column("invoice", "total"), column("line", "amount"))]))
    """)

    assert found == [[422] * 9 + [409, 409, 422], [200], "this line is kept", True]


def test_functions_that_change_each_others_record_without_end_are_stopped(run):
    found = run("""
        status = send("POST", "/line/", {"amount": 1, "invoice": 1})
        print(json.dumps([status, column("line", "amount"), any("runs without end" in line for line in log.lines)
                          or "logged by the server"]))
    """, """
        def after_change_Line(line, db):
            line.invoice.total = (line.invoice.total or 0) + 1


        def after_change_Invoice(invoice, db):
            for line in invoice.lines:
                line.amount += 1
    """)

    assert found[:2] == [500, []]


NEARLY = """
    from sqlalchemy import event
    from sql_alchemy import Invoice


    def check_invoices(invoice, db):
        pass


    def before_deleted_Line(line, db):
        pass


    async def check_Tag(tag, db):
        pass


    def check_Customer(customer):
        pass


    def check_password(password, hashed):
        pass
"""


def test_a_name_that_nearly_fits_is_said_when_generating_and_when_starting(run, caplog):
    with caplog.at_level(logging.WARNING):
        found = run("""
            import importlib
            importlib.reload(main_api)  # the log of this process starts after the first import
            print(json.dumps([line for line in log.lines if "extensions.py" in line]))
        """, NEARLY)

    said = "extensions.py: check_invoices is not run by its name. Is it meant to be check_Invoice?"
    assert said in caplog.text and "check_password" not in caplog.text
    assert sorted(line.split("extensions.py: ")[1] for line in found) == [
        "before_deleted_Line is not run by its name. Is it meant to be before_delete_Line?",
        "check_Customer is not run by its name: write it as def check_Customer(record, db)",
        "check_Tag is not run by its name: write it as def check_Tag(record, db)",
        said.split("extensions.py: ")[1],
    ]


@pytest.mark.parametrize("extensions", [
    None,
    "def setup(app):\n    pass\n",
    # The listener that the guide of 9.1.0 shows, and functions of other kinds
    "def check_invoice(mapper, connection, invoice):\n    pass\n\n\ndef check_password(password, hashed):\n    pass\n",
    # Listeners with exactly such a name
    "from sqlalchemy import event\nfrom sql_alchemy import Invoice\n\n\n@event.listens_for(Invoice, 'before_insert')\n"
    "def check_Invoice(mapper, connection, invoice):\n    pass\n",
    "from sqlalchemy.event import listen\nfrom sql_alchemy import Line\n\n\ndef check_Line(mapper, connection, line):\n"
    "    pass\n\n\nlisten(Line, 'before_insert', check_Line)\n",
    "def broken(:\n",
])
def test_an_app_without_such_functions_gets_the_same_files(tmp_path, extensions):
    folders = [tmp_path / "plain", tmp_path / "own"]
    for folder in folders:
        folder.mkdir()
        if extensions is not None and folder.name == "own":
            (folder / "extensions.py").write_text(extensions, encoding="utf-8")
        BackendGenerator(_model(), output_dir=str(folder)).generate()

    plain, own = ({path.relative_to(folder): path.read_bytes() for path in folder.rglob("*.py")
                   if path.name != "extensions.py"} for folder in folders)
    assert plain == own
    assert b"FUNCTIONS" not in plain[next(path for path in plain if path.name == "database.py")]


def test_the_functions_see_the_computed_values_and_run_when_one_changes(run_generated_backend, tmp_path):
    model = _model()
    invoice = model.get_class_by_name("Invoice")
    model.constraints = {Constraint("total", invoice, "context Invoice inv total: self.total = self.lines.amount->sum()", "OCL")}
    (tmp_path / "extensions.py").write_text(textwrap.dedent("""
        from fastapi import HTTPException


        def check_Invoice(invoice, db):
            if invoice.total > 100:
                raise HTTPException(422, f"{invoice.total:g} is too much")


        def after_change_Invoice(invoice, db):
            invoice.customer.spent = sum(other.total for other in invoice.customer.invoices)
    """), encoding="utf-8")

    found = run_generated_backend(model, textwrap.dedent(START) + textwrap.dedent("""
        found = [send("POST", "/line/bulk/", [{"amount": 60, "invoice": 1}, {"amount": 50, "invoice": 2}]),
                 client.post("/line/", json={"amount": 41, "invoice": 1}).json()["detail"],
                 send("PUT", "/line/2/", {"amount": 10, "invoice": 1}), send("DELETE", "/line/1/")]
        print(json.dumps([found, column("invoice", "total"), column("customer", "spent")]))
    """), uniform_responses=True)

    assert found == [[200, "101 is too much", 200, 200], [10, 0], [10]]


def test_deleting_one_side_of_a_link_counts_for_the_other(run):
    found = run("""
        for name in "xyz":
            send("POST", "/tag/", {"name": name})
        send("PUT", "/invoice/1/", {"status": "OPEN", "tags": [1, 2, 3]})
        found = []
        for request in (("DELETE", "/tag/3/"), ("DELETE", "/invoice/1/tags/2/"), ("DELETE", "/tag/1/"),
                        ("DELETE", "/tag/bulk/", [1]), ("DELETE", "/invoice/1/")):
            found.append([send(*request), column("invoice", "total"), len(column("tag", "name"))])
        print(json.dumps(found))
    """, """
        from fastapi import HTTPException


        def check_Invoice(invoice, db):
            if invoice.total and not invoice.tags:
                raise HTTPException(422, "a tag is needed")


        def after_change_Invoice(invoice, db):
            invoice.total = 10 * len(invoice.tags) or invoice.total
    """)

    # The last tag stays, whichever way it is taken; an invoice that goes too needs none.
    assert found == [[200, [20, 0], 2], [200, [10, 0], 2], [422, [10, 0], 2], [422, [10, 0], 2], [200, [0], 2]]


def test_a_listener_with_such_a_name_is_left_to_sqlalchemy(run):
    found = run("""
        import importlib
        status = [send("POST", "/tag/", {"name": name}) for name in ("bad", "good")]
        importlib.reload(main_api)
        print(json.dumps([status, send("POST", "/line/", {"amount": 13, "invoice": 1}),
                          [line for line in log.lines if "extensions.py" in line]]))
    """, """
        from fastapi import HTTPException
        from sqlalchemy import event
        from sql_alchemy import Tag


        @event.listens_for(Tag, "before_insert")
        def check_Tag(mapper, connection, tag):
            if tag.name == "bad":
                raise HTTPException(422, "a bad tag")


        def check_Line(line, db):
            raise HTTPException(422, "never")
    """)

    assert found == [[422, 200], 422, []]


def test_an_app_that_is_older_than_its_first_function_is_found(tmp_path):
    BackendGenerator(_model(), output_dir=str(tmp_path)).generate()
    extensions = tmp_path / "extensions.py"
    assert not functions_not_run(str(tmp_path))
    extensions.write_text("def setup(app):\n    pass\n\n\ndef check_Status(status, other):\n    pass\n", encoding="utf-8")
    assert not functions_not_run(str(tmp_path))
    extensions.write_text("def check_Line(line, db):\n    pass\n", encoding="utf-8")
    assert functions_not_run(str(tmp_path))
    BackendGenerator(_model(), output_dir=str(tmp_path)).generate()
    assert not functions_not_run(str(tmp_path))


def test_a_function_for_a_class_that_the_model_does_not_have_is_found(tmp_path, caplog):
    """Before: nobody said that ``check_Bill`` never runs, after a rename of Bill for example."""
    generator = BackendGenerator(_model(), output_dir=str(tmp_path))
    generator.generate()
    (tmp_path / "extensions.py").write_text(textwrap.dedent("""
        from sqlalchemy import event
        from sql_alchemy import Line
        from rules import before_delete_Receipt


        def check_Invoice(invoice, db):
            check_Amount(invoice, db)


        def check_Bill(bill, db):
            pass


        def after_change_bill(bill, db):
            pass


        def check_Amount(invoice, db):  # called above
            pass


        def check_password(password, hashed):
            pass


        def check_Code(code):
            pass


        @event.listens_for(Line, "before_insert")
        def check_Old(mapper, connection, line):
            pass
    """), encoding="utf-8")

    assert [name for _, name in rules_without_class(str(tmp_path))] == [
        "before_delete_Receipt", "check_Bill", "after_change_bill"]
    with caplog.at_level(logging.WARNING):
        generator.generate()
    assert "extensions.py: check_Bill is not run, as the model has no class Bill" in caplog.text
