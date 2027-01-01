"""What ``besser guide TOPIC`` prints: what the guide of ``agent_files`` leaves out, as an agent reads the guide in
every request and most work needs one topic at most.

``<backend>`` and ``<frontend>`` are the folders of the project's generated code; ``agent_files.guide_topic`` fills
them in. The examples are on the two classes of the guide's own example, in order: ``tests/cli/test_guide_topics.py``
runs every one of them.
"""

from __future__ import annotations

_MODEL = """\
## Changing the classes

Each line goes after `besser model`, or is a line of `besser model batch -`, where a line can use what an earlier
one adds. `Customer` and `Invoice` are those of the guide's example.
```
add-class Document title:str --abstract
add-class Quote valid:bool=false --parent Document
add-parent Invoice Document
add-attribute Customer "phone:str?" score:int=0 status:Status=OPEN
add-attribute Customer code:str --unique
add-attribute Invoice "sent:datetime?" --read-only
add-attribute Invoice "tax:float?" --derived
add-class Product name:str price:float=0
add-association customer_favorite "fans:Customer[*]" "favorite:Product[0..1]"
add-association-class Line "invoices:Invoice[*]" "products:Product[*]" amount:int=1
add-method Invoice "discount(rate:float) -> float" --code "def discount(self, rate): return self.total * rate"
add-constraint Invoice "self.total >= 0"
set-enum Status OPEN SENT PAID LATE
set-attribute Product.price ":int?=0"
set-attribute Product.price "="
set-attribute Invoice.due "=2024-01-31"
set-attribute Customer.score --read-only
set-attribute Customer.score --no-read-only
set-multiplicity Customer.favorite "[1]"
set-abstract Document false
remove-parent Invoice Document
rename Invoice.number reference
rename Status.LATE OVERDUE
rename Product.fans buyers
rename Customer Client
rename Library Billing
remove Client.phone
remove Quote
```
- `add-attribute`: a default does not make an attribute optional: `score` can be left out, not null; only `?` takes
  null. `--unique`: no duplicates (409). `--read-only`: sent values are ignored. `--derived`: the server computes it
  (`besser guide code` shows how).
- `add-association`: `[1]`: a customer requires one, `[0..1]`: it can have none.
- `add-method`: run on the object, which is then saved; without `--code` its route answers 501.
- `set-enum` sets all the literals. `set-attribute` changes type, `?` and default in place: `"="` drops the default; a
  date's is a day, never `now`. `--no-derived` and `--no-read-only` undo the two marks.
- `rename` takes a class, attribute, literal, association end or the model itself (`Library` in a new project). Run it
  once: again, it fails, as the old name is gone. A class is removed with its associations.
- `rename` and `remove` print each line of your own code that still uses the name: change those, but not an
  `old_records.py` that has run.
- Edit `model.py` by hand only where a command says so.
"""

_PAGES = """\
## Pages

Pages (React) come from the GUI model in `model.py`. In a project without pages the first `add-screen` says what to
change in `besser.toml`. Each line goes after `besser model`, or is a line of `besser model batch -`; `Customer`,
`Invoice` and the page `/overview` are those of the guide's example.
```
add-class Payment day:date amount:float=0 --screen --route /payments
add-class Product name:str
add-screen Product --title Catalog --route /catalog --rows 10
add-screen Product --rows 20
order-columns Invoice number customer.name
add-column Invoice customer.email --label Email
add-page "Sales overview" --route /sales --main
add-card /sales "Open" sum:Invoice.total --where "status == OPEN and total > 0"
add-chart /sales "Payments" sum:Payment.amount --by day --kind line
add-link /invoices "API" http://localhost:8000/docs
add-screen Invoice --title "Late invoices" --where "status == OPEN and due < today"
add-action Invoice pay status=PAID --when "status == OPEN"
add-record-page Customer
add-export Invoice number total customer.name
add-summary Invoice --by status --of total
set-title /sales "Sales"
set-main /overview
remove-card /sales "Open"
remove-chart /sales "Payments"
remove-link /invoices "API"
remove-page /sales
rename Product Article --keep-pages
```
- `add-screen`: a page with a table of the class, to add, edit and delete, at `/invoices` without `--route`. `--rows` (5 without it) alone changes a page that exists. `add-class` with `--screen` takes the same options.
- The second page brings a menu that links every page (`--no-menu`: a button on the main page opens it); new pages join
  it. `add-menu` adds it to pages without one.
- A table shows the class's attributes, its parents', and the record each to-one end leads to (`--no-related`: not).
  `add-column` adds another attribute of that record; its `--label` renames a column that is there. `order-columns`:
  these columns first.
- Cards and charts: `count:Invoice`, or `sum avg min max median` of an attribute, and `--where`. `--kind bar`, `line` or
  `pie`. To change one, remove it and add it again.
- `add-link`: the address is used as given. A route of the backend needs all of it.
- No code is needed for these: a page of some records (`add-screen --where`), a button that changes a record
  (`add-action`; 400 unless `--when` holds), the page of one record with its related lists (`add-record-page`), and two
  addresses with the filters of the lists, `GET /invoice/export/` (CSV) and `GET /invoice/summary/` (count, sum, average,
  share per group). Add the last two only when asked for: tables have a CSV button, `add-chart` draws groups.
- Pages follow the model: attributes added, renamed or removed are columns too. A removed attribute or class takes its
  cards, charts and page along. A renamed class renames the page titled after it and its route, not with `--keep-pages`.
- `besser info model.py` lists each page's route, table, cards and charts.
"""

_UI = """\
## Hand-written UI

What the page commands cannot make goes in `<frontend>/src/extensions.tsx`, which is yours; never edit a generated
page. Type each export `Extensions["routes"]`... (`import type { Extensions } from "./extensions.runtime"`):
- `routes` `[{path, element}]`, `menuLinks` `[{label, to}]`.
- By page: `pageTops` `{Invoices: <X />}` goes under the menu, above the page's content; `pageSections` at its end.
  The key is the screen's name in `besser info`, or the page's where it says `(page X)`.
- By class: `columns` `{Invoice: [{label, render}]}`, `tableLinks` `{Invoice: [{label, href}]}`, `rowActions`
  `{Invoice: [{label, onClick}]}`.

A whole page of your own, with the menu and the look of the generated ones, and each record with those it is linked to:
```tsx
import { useEffect, useState } from "react";
import { invoiceApi } from "./api/generated/client";
import type { InvoiceDetailed } from "./api/generated/types";
import { Navigation } from "./components/Navigation"; // there once the app has a menu
import type { Extensions } from "./extensions.runtime";

const OpenInvoices = () => {
  const [invoices, setInvoices] = useState<InvoiceDetailed[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    invoiceApi.listDetailed().then(setInvoices, (reason) => setError(reason.message));
  }, []);
  return (
    <div>
      <Navigation current="/open" />
      <div className="max-w-5xl mx-auto px-6 py-6">
        <h1 className="text-2xl font-bold text-slate-900 mb-4">Open invoices</h1>
        {error && <p role="alert">{error}</p>}
        <ul>
          {invoices.filter((invoice) => invoice.status === "OPEN").map((invoice) => (
            <li key={invoice.id}>{invoice.number}: {invoice.customer?.name}</li>
          ))}
        </ul>
      </div>
    </div>
  );
};

export const routes: Extensions["routes"] = [{ path: "/open", element: <OpenInvoices /> }];
export const menuLinks: Extensions["menuLinks"] = [{ label: "Open invoices", to: "/open" }];
```
A plain table needs no code: `add-screen` makes it, with 5 rows a page unless `--rows 10` says otherwise.

Call the API with `./api/generated/client`: per class `await invoiceApi.list()`, `.get(id)`, `.create(body)`,
`.update(id, body)`, `.delete(id)`; a route of yours `await apiRequest<R>("POST", "/invoice/3/pay/", { body })`; a
failure throws `ApiError`. The backend's address: `API_BASE_URL`.

A generated frontend holds the components that its pages use. `besser component add FormBlock` brings another one of
BESSER's library for your code. `besser component remove-unused` lists the files that nothing uses; with `--yes` it
deletes them: only when the user agreed to that list.
"""

_CODE = """\
## Backend code of your own

Routes, middleware, startup hooks and rules go in `<backend>/extensions.py`, a file no build overwrites. This one works
on the guide's example:
```python
from fastapi import Depends, HTTPException

from database import get_db
from pydantic_classes import CustomerCreate
from sql_alchemy import Invoice, Status


def setup(app):  # after the generated routes; before_routers(app): routes that win over them
    @app.post("/invoice/{invoice_id}/pay/")
    def pay(invoice_id: int, db=Depends(get_db)):
        invoice = db.get(Invoice, invoice_id)
        if invoice is None:
            raise HTTPException(404)
        invoice.status = Status.PAID
        db.commit()
        return {"id": invoice.id, "status": invoice.status.name, "customer": invoice.customer.name}

    @app.post("/customer/check/")
    def check_customer(customer: CustomerCreate):  # the request body of a generated class
        return {"ok": "@" in (customer.email or "")}


def check_Invoice(invoice, db):  # run by its name
    if invoice.status is Status.PAID and not invoice.total:
        raise HTTPException(422, "an invoice of 0 cannot be paid")
```
- An association end is a relationship of its name, a to-one end also a column `<end>_id`. An enumeration attribute
  read from the database is a Python `Enum` (`invoice.status.name == "PAID"`).
- A rule: `besser model add-constraint Invoice "self.total >= 0"` if it answers "enforces it" (422, and the sample
  values of the generated tests respect it), else a function as above. For a class `X` of the model, on every route and
  for its subclasses: `check_X(x, db)` before a new or changed one is stored, `before_delete_X` (409 keeps it),
  `after_change_X` after a create, change or delete: what it sets is stored too. None commits. They run once
  `besser apply` has built the backend with the first of them.
- A rule on a change: `check_X(x, db, before)`. `before` has the attributes and to-one ends of `x` as they were before
  the request (`before.status`, `before.customer`), no to-many ends, and is `None` for a new `x`.
- The value of a `--derived` attribute is a rule too: `besser model add-constraint Invoice "self.tax = self.total * 0.2"`
  computes it on every change, also of linked objects (`self.lines.amount->sum()`) and for old records. What OCL cannot
  say, `after_change_Invoice` sets.
- Other code lives outside the generated folders. A model `.py` file only builds the model; a GUI model goes in the same
  file as its domain model.
"""

_API = """\
## The API of the `backend`

Per class `X` (`x`: its name in lower case): `POST /x/`, `GET /x/`, `GET|PUT|DELETE /x/{x_id}/`, a `Method` as
`POST /x/{x_id}/methods/<name>/` (body `{"params": {"rate": 0.1}}`), and more: `besser info model.py` lists them,
`besser plan` says why each is there.

Bodies take the attributes (a date `"2024-01-31"`, an enumeration a literal's name) and each end by name
(`"customer": 3`, `"products": [1, 2]`). An end with lower bound 1 is required (422 when missing or empty) unless the other
class holds the link (one-to-many, 1:1). An unknown id is 404.

An object is `{attributes, "id", "<end>_id" per to-one end}`. `GET /x/` answers a list of them.
"""
_UNIFORM = """\
`GET /x/{x_id}/`, `POST` and `PUT` answer `{"x": object}` plus the ids per to-many end, under the end's
name as in the body (`"products": [1, 2]`) and as `"<end>_ids"` or `"<other class>_ids"`.
"""
_NOT_UNIFORM = """\
`GET /x/{x_id}/` answers `{"x": object}` plus the ids per to-many end, under the end's name as in the body
(`"products": [1, 2]`) and as `"<end>_ids"` or `"<other class>_ids"`. `POST` and `PUT` answer the same if `X` has a
to-many end, else the bare object: read it as `body.get("x", body)`.
"""
_API_END = "An association class answers the bare object.\n"

_TESTS = """\
## Tests

`besser apply` runs `test` of `besser.toml`: the generated tests of every class's routes, and yours. Write tests only
for your own code, in `tests/`, with the `client` fixture (a TestClient on an empty database, no import needed):
```python
def test_customers(client):
    customer = client.post("/customer/", json={"name": "Ada"})
    assert customer.status_code == 200
```
"""
_NO_TESTS = """\
## Tests

This project does not generate its API's tests (`tests = true` in the output's `options` does). Set
`test = "python -m pytest -q"` in `besser.toml`, which `besser apply` runs, and give the tests a `client` fixture in
`tests/conftest.py`:
```python
import os, sys, tempfile, pytest
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
sys.path.insert(0, f"{os.path.dirname(__file__)}/../<backend>")
from fastapi.testclient import TestClient
from main_api import app
client = pytest.fixture(lambda: TestClient(app))
```
"""

_RUN = """\
## Running it, and its database

- `besser run` starts it (a `web_app` with Docker; without Docker each part by its folder, as `besser run <backend>`).
  `besser run --check` tries it on an empty database and stops it, without Docker one part after the other.
- After a model change the backend updates its database (`<backend>/data/*.db`) at the next start and keeps the rows, also
  after `besser model rename`, or stops and says why.
- What needs code, such as one field split into two, goes in `<backend>/old_records.py`, a file no build overwrites. It
  runs once per content, after a copy and in one transaction: once it has run, edit it only to replace the content for
  the next change, or remove it. The old column stays:
```python
from sqlalchemy import text
def update(connection):
    connection.execute(text("ALTER TABLE customer ADD COLUMN city VARCHAR"))  # the table of Customer, a new attribute
    for id, address in connection.execute(text("SELECT id, address FROM customer")).all():
        connection.execute(text("UPDATE customer SET city = :city WHERE id = :id"),
                           {"id": id, "city": address.split(",")[-1].strip()})
```
- A new required field that old records lack: keep it required and fill the old records in `old_records.py`.
- After a rename by hand, with the application stopped: `besser migrate --rename Customer=Client`, `--dry-run` first. When
  values would be lost its error is the command to run: ask the user before a `--drop`.
"""

_SETTINGS = """\
## Settings

`besser plan` lists the files, routes and packages that a build makes, and why, and writes nothing.
`besser generators` lists the options of every generator. They go in `options = { ... }` of the output in `besser.toml`,
then run `besser apply`:
- `extra_routes`: `"none"`, `"auto"`, or some of `["bulk", "paginated", "links"]`: routes for several records at once, for
  a page of a list, for the links of a record.
- `list_search = true`: search and value ranges on the lists. `http_methods`: which operations the API offers.
- `docker`, `docs`, `launcher`: `true` or `false`, with or without those files (the Docker files need the launcher).
- What a setting leaves out stays in an app that has it, with a warning that lists it. `remove_left_out = true` takes
  it out: only when the user agreed to that list.
"""

# What each topic is for, as the guide lists it. The guide of an agent project names "agent" itself.
TOPICS = {
    "model": "inheritance, unique, read-only, computed, association classes, methods, renames",
    "pages": "columns, menu, cards, charts, links, buttons, record pages, exports",
    "ui": "hand-written UI, the API client, components",
    "code": "a route and a rule to copy",
    "api": "request bodies and answers",
    "tests": "the `client` fixture",
    "run": "start it, old rows (`old_records.py`, `besser migrate`)",
    "settings": "options of `besser.toml`, what a build makes",
    "agent": "every change to a conversational agent",
}
_TEXTS = {"model": _MODEL, "pages": _PAGES, "ui": _UI, "code": _CODE, "run": _RUN, "settings": _SETTINGS}


def topic_text(topic: str, tests: bool = True, uniform_responses: bool = True) -> str:
    """The text of ``topic``, for a backend that generates its ``tests`` and answers with ``uniform_responses``."""
    if topic == "agent":
        # Here, not above: the package imports the agent generator, which no other command needs.
        from besser.generators.agents.coding_agent_guide import CODING_AGENT_TOPIC

        return CODING_AGENT_TOPIC
    if topic == "api":
        return _API + (_UNIFORM if uniform_responses else _NOT_UNIFORM) + _API_END
    if topic == "tests":
        return _TESTS if tests else _NO_TESTS
    return _TEXTS[topic]
