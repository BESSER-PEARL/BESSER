React Generator
===============

The React Generator produces a modern React frontend application from your GUI model. 
It is used internally by the :doc:`full_web_app` generator to create the frontend.
It is also one of the :doc:`Spec-Driven Agent's <../spec_driven_agent/index>`
generator tools, so an agentic run can produce this frontend and then customise
it further.

Overview
--------

The React Generator creates:

- **Pages**: React components for each screen in your GUI model
- **Components**: Reusable UI components (tables, forms, charts)
- **Contexts**: React contexts for state management
- **Routing**: Application navigation setup
- **API client**: a typed client of the generated backend (``src/api/generated/``)

Typed API client
----------------

``src/api/generated/types.ts`` and ``src/api/generated/client.ts`` are rendered from the
same route list the :doc:`backend` writes as ``api_contract.json``, so the client calls
exactly the routes the backend serves. Per class, an object such as ``taskApi`` has one
function per route: ``list``, ``listDetailed`` (``?detailed=true``), ``count``, ``page``
(``skip``/``limit``), ``search``, ``get``, ``create``, ``bulkCreate``, ``update``,
``delete``, ``bulkDelete``, ``relations.<end>.list``/``add``/``remove`` (and ``links``
for an association class) and ``methods.<name>``. ``apiSystem`` covers ``/``,
``/health`` and ``/statistics``. The names ``client.ts`` fixes (``API_BASE_URL``,
``ApiError``, ``apiRequest``, ``apiUrl``, ``apiSystem``, ``ApiPage``, ...) start with
``api`` and never end in ``Api``, so no class's object can take one; a type ``types.ts``
derives that is already a class or enumeration of the model gets a number
(``TaskCreate2`` when the model has a class ``TaskCreate``).

The client hides the backend's response wrappers: ``get``, ``create`` and ``update``
return the record, a relation reader returns an array, and a method takes its arguments
flat and adds the ``{"params": ...}`` body itself. ``types.ts`` states the keys a body
writes (``TaskCreate``: the association end, such as ``project``) apart from the keys a
record reads (``Task``: the foreign key column, such as ``project_id``), with
enumerations as literal unions, so ``tsc`` rejects a call that guesses a key or a shape.
Every failure is thrown as one ``ApiError`` (``status``, ``message``, ``fields``, and the
response ``body``) for every error body the backend sends; ``status`` is ``0`` when the
backend was not reached. Requests go through axios, so the app's ``axios.defaults`` and
interceptors (an ``Authorization`` header, for instance) apply to every call.

``API_BASE_URL`` in ``client.ts`` is the one place the backend's address is read
(``VITE_API_URL`` when the build sets it, else port 8000 of the host the page was opened on,
so a phone that opens the app at the computer's network address calls that computer; a
relative one such as ``/api`` behind a same-origin proxy works too); the runtime blocks and ``MethodButton`` use it,
and the runtime blocks' requests go through the client's ``apiRequest``, which joins it
to the path it is given (pass a path, not a URL already joined to the base). The client assumes the backend generated with every HTTP method, as the
:doc:`full_web_app` generator does.

``ReactGenerator(model, None, output_dir).generate_api_client()`` writes only these two
files, byte for byte as ``generate()`` writes them; it needs the domain model alone.

Generated Components
--------------------

TableComponent
^^^^^^^^^^^^^^

Dynamic data tables with:

- Sorting and filtering (``components/table/tableData.ts``) by the value a cell
  shows: numbers and dates by value, text without regard to case and with the
  numbers inside it in order ("Room 9" before "Room 12"), a text column that holds only
  numbers by their value, a relation column by the
  related record's shown attribute, empty cells last. An enumeration column is
  filtered by choosing one of its literals. When no row passes the filters the
  table says so and offers to clear them
- Enumeration literals offered in the model's order (columns, Add/Edit dialog,
  association class fields, method parameters)
- Values shown by their attribute's type (``formatValue`` in
  ``runtime/humanize.ts``): a date, datetime or time in the browser's locale,
  a boolean as Yes/No (empty when not set), an enumeration literal as words
  (``inProgress`` reads "In progress"). The cells, column filters and dialog
  selects show the same label; sorting, filtering and the API keep the raw value
- Pagination
- A "Download CSV" button: the rows the filters keep, on all pages and in the order
  shown, with the model's columns. Dates, times and numbers are written as the API
  sends them, other values as the cells show them, and a text a spreadsheet would run
  as a formula gets a leading ``'``. Columns added by ``src/extensions.tsx`` are not in it
- Add/Edit modals with form validation; an empty field of an ``is_optional``
  attribute (``"nullable": true`` in ``formColumns``) is saved as ``null``, not
  ``""`` or ``0``
- The value range of an ``int`` or ``float`` attribute (``"minValue"`` and
  ``"maxValue"`` in ``formColumns``, present only for the bounds the model sets
  on a stored, single-valued attribute)
  becomes ``min`` and ``max`` on the number input, and a value outside it is
  refused by the dialog ("Age must be between 0 and 130") before the request
  is sent
- A mandatory link that can wait because it closes a circle of mandatory links
  (``"deferred": true`` in ``formColumns``, see :ref:`links that can wait <links-that-can-wait>`) is marked
  "can be added later" instead of required. Once a record has it, the dialog asks for
  one as the API does. A link with nothing to choose from says so ("No customer yet.
  Add one first.")
- After a save, a message above the rows that names the record ("Customer "Ada" saved.")
  and the mandatory links it still misses. The table turns to the page the record is on
  and marks its row; when a filter hides it, the message says that
- A confirmation prompt that names the record before a row's delete icon removes it
- Backend validation error display (keeps modal open on error)
- The dialog can be used with the keyboard and a screen reader: it takes the
  focus and gives it back, Tab stays inside it, and a refused save marks the
  fields to correct and moves to the first one. Closing it by Escape or × asks
  before discarding what was entered, and a click beside it then does nothing.
  A row is selected with Enter or Space as well as with a click
- Support for all relationship types (1:1, 1:N, N:M)
- Lookup fields for related entities; the Add/Edit dialog offers only the
  relationships the backend ``<Entity>Create`` schema accepts (the same rule
  as the Pydantic generator), so the non-owning side of a 1:1 association
  has no field whose value the backend would drop
- Display-only form fields: a ``formColumns`` entry with ``"readOnly": true``
  is shown in the Add/Edit dialog but cannot be edited, is not validated as
  required, and is left out of the POST/PUT body (the server owns the value)
- The binding's filter (``DataBinding.filter_expression``) applied to the rows,
  as charts and metric cards apply it, also after a write reloads them. A text
  filter joins conditions with ``and``, and a condition may stand in parentheses;
  there is no ``or``
- Opt-in options a page can pass in ``options``: ``rowLink`` (a route a row
  click opens, each ``{field}`` replaced by the row's value), ``initialFilters``
  (column filter values to start with), ``emptyText`` (the empty state's text)
  ``rowActions`` (``[{label, onClick(row)}]``, extra buttons per row) and ``canCreate``
  (``false`` hides the Add button; generated for a table of an abstract class, whose
  objects the backend creates as one of its subclasses). A
  table that sets none renders as before.

MethodButton
^^^^^^^^^^^^

Executes class and instance methods with:

- Parameter input modal for methods with parameters, each labelled by its
  name made readable (``min_pages`` shows as "Min pages"), as in the table dialog
- Automatic type handling (int, float, bool, string, date, time)
- An instance method runs on the row selected in its table, addressed by the
  class's key (its ``is_id`` attribute, else ``id``); a parameter typed by a
  class is chosen from that class's records and sent as their key. A method
  without ``self`` needs no row
- Detailed error display for 500 errors; a method modeled without an
  implementation (the backend answers 501) shows "This action is not
  available yet."
- Modal stays open on error for retry
- A reload of the data shown on the page after execution (see `Data refresh`_)

CrudButton
^^^^^^^^^^

A ``Button`` whose ``actionType`` is ``Create``, ``Update`` or ``Delete``
acts through the table bound to its entity, reusing that table's dialog,
endpoint and selected row:

- **Create** opens the table's Add dialog (POST ``/<entity>/``).
- **Update** opens the Edit dialog on the table's selected row (PUT).
- **Delete** deletes the selected row (DELETE), after a confirmation prompt that names it
  when ``confirmation_required`` is set.

The table is the button's ``instance_source`` or, failing that, the table
bound to the button's ``entity_class`` on the same screen. A create button
with no such table on its screen navigates to the first screen that has one
and opens its dialog there. Update and delete report "Select a row in the
table first" when nothing is selected; the confirmation prompt comes only once
the action can run. A CRUD button with no bound table is
rendered as a plain button.

FormBlock
^^^^^^^^^

A ``Form`` bound to a class (``Form.data_binding``) is rendered as a
``FormBlock`` around its fields. Submitting it POSTs ``/<class>/`` with the
value of every input bound to an attribute (typed from the attribute: int,
float, bool, text; an empty field is left out so the backend applies its
default), shows a success or error message (the backend's validation detail),
and clears the form on success. Fields keep their labels and their ``required``
flag; the submit button shows the form's ``submit_label`` and carries the classes
of the design's own submit button (kept on the form as ``data-submit-class``). An
unbound form is rendered as a plain ``<form>`` that does not submit.

A class with a mandatory to-one association (an order line that must reference
its order) cannot be created from its attributes alone. For each such
association end that no input of the form supplies, the form gets a
``LookupSelect``: a select of the related class's records that posts the chosen
record's key. An input or select named after a to-one association end (its
``name`` or ``data-field-name``) is bound to that end and rendered as the same
select. It reads its options the way the table's Add/Edit dialog does
(``runtime/lookup.ts``).

Navigation
^^^^^^^^^^

A ``Link`` or ``MenuItem`` whose URL is the route of one of the GUI's own screens
is opened through the router, so the app is not reloaded; any other URL, and a
link with ``target="_blank"``, stays a plain anchor. When the GUI comes from the
web editor, a link names its page by a ``data-navigate-to`` attribute or by a
site-relative ``href`` matching the page's route, name or id.

A ``<nav>`` bar's fixed ``height`` is generated as its ``min-height``, except for a
bar that scrolls inside its height (an ``overflow`` other than ``visible``), one
positioned ``fixed`` or ``absolute``, and one of height 0. On a screen
640 px wide or narrower, the bar and its direct children wrap their items onto
more lines (``src/index.css``), so its links stay on the screen and the bar grows
to fit them. The rule is in the ``base`` layer: any rule of the design, such as
a tab strip that scrolls sideways on a phone, takes precedence.

A page's route is the route set on the page in the web editor when it is URL-safe
(letters of any script, digits, ``_``, ``-`` and ``/``). Otherwise it is ``/`` and the page name
in lower case, with every run of characters other than letters (of any script),
digits and ``_`` as one hyphen and no hyphen at either end (``Orders & Returns``
gives ``/orders-returns``). A route another page already has is numbered (``-2``,
``-3``) in the order of the pages' ids, so reordering pages does not swap them.

Earlier versions used the name in lower case with each space as a hyphen and
ignored the route set in the editor. A page's route changes when that old route
held a character other than a letter, digit, ``_`` or ``-`` (``My.Page`` was
``/my.page``, now ``/my-page``), two hyphens in a row or a hyphen at either end
(a name with repeated, leading or trailing spaces), or when the page has a URL-safe
route of its own in the editor. Links written with an old route still open their
page; a bookmark of an old route opens the main page.

Phones and dark mode
^^^^^^^^^^^^^^^^^^^^

On a screen 640 px wide or narrower, a table shows each record as a card with a
label and a value per line and its Edit and Delete buttons on a line below them, one
under the other in a card too narrow for both; "Sort and filter" opens the column
headers. The Add/Edit dialog has one column. There, and on any touch screen, buttons,
icons and fields are at least 44 x 44 px, and so are the links in tables, forms,
navigation bars and the footer. Any other link keeps the height of its text. The rules
that size a design's own elements are in the ``base`` layer, so the design's own rules
win.

A table wider than its card scrolls sideways; on a touch screen each row's Edit and
Delete stay in view at its end.

The app follows the light or dark setting of the device. ``src/index.css`` holds the
dark colours, one variable per role (``--bsr-page``, ``--bsr-surface``,
``--bsr-text``, ...); a component names a role with its light colour as the fallback,
and the variables are set only while the device is dark. The colours the web editor
gives its own blocks and default screens are written the same way, until they are
changed (``besser/generators/react/editor_colors.py``). The main colours of the design
system stay, but where the text of a block does not read on them, like the white text on
the gradient of the Hero and Call to Action blocks, the block gets a darker shade of
them while the device is dark.

Colours set in the GUI model win (``src/components/runtime/surfaces.ts``): an element
with a light background or a background picture of its own keeps the light look with all
it contains. A page whose whole design lies on such an element, like the bundled Museum
project, therefore stays light on a dark device, with its footer and its dialogs. Only a
text colour too dark to read on the dark page is lightened, in its own hue, to a contrast
of at least 4.5:1. The same holds for what a hand-written column of ``src/extensions.tsx``
shows in a table. Where the dark page shows through a see-through background, that
background stays, and a text that does not read on the colour seen there is lightened or
darkened to the same contrast; over a picture or a gradient it stays as it is. While the
design itself changes colours there, for example in a ``:hover`` or ``:focus`` rule, the
colours of the design show.

Data refresh
^^^^^^^^^^^^

Every successful write made through a runtime component (a table's dialog or
delete, a bound form, a method button) bumps one data version
(``runtime/dataVersion.ts``); tables, metric cards, charts, data lists and maps
reload when it changes. A record saved in one component therefore shows up in
the others on the page without a reload. Custom code that writes to the backend
calls ``notifyDataChanged()`` to get the same effect.

When a request gets no answer, ``runtime/apiStatus.ts`` asks the backend's ``/health`` route. While
that does not answer either, a notice above every page (``runtime/ApiNotice.tsx``, placed in
``src/index.tsx``) says so, with the address of the API and a "Try again" button. The app also asks
again every five seconds. Once the API answers, the data version is bumped: what could not be
loaded is loaded, without a reload of the page and without losing what an open form holds. Custom
code takes part when it sends its requests with ``apiRequest`` or ``axios`` and reloads on
``useDataVersion()``.

The table context's ``refreshTable`` and ``registerTableRefresh`` are deprecated:
generated tables no longer register a refresh function, ``refreshTable`` calls
``notifyDataChanged()`` (and a function custom code registered for that table).

Chart Components
^^^^^^^^^^^^^^^^

Visualization components including:

- Line charts
- Bar charts
- Pie charts
- Data binding to backend entities
- A series appears in the legend and tooltip under its ``label``; its ``name``
  is the key of its values in the chart data
- Aggregation: a series with an ``aggregation`` groups the records by its
  label field and shows one value per group (``count``, ``sum``, ``avg``,
  ``min``, ``max``, ``median``, ``first``, ``last``); a bound series without a
  value field counts the records per label. A chart without series whose own
  binding has an ``aggregation`` is grouped the same way. Groups labelled by
  dates are in the order of time, others in the order of the records
- Endpoint: a series (or the chart's own binding) whose binding has an
  ``endpoint`` fetches it instead of the class's CRUD list (``/<class>/``), as
  written: a relative path is resolved against ``VITE_API_URL``, and a filter
  applies to the rows it returns instead of becoming query parameters

Metric cards (``MetricCardBlock``) show their binding's ``aggregation`` over all
records; without one, the sum of the bound field, or the number of records when
no field is bound. No trend is computed: ``show_trend``, ``positive_color`` and
``negative_color`` are carried in the page's metric data but draw nothing, and
``MetricCardComponent`` takes no trend properties. A card whose binding has an ``endpoint`` fetches it instead
of the CRUD list, and applies the binding's filter to the rows it returns. The response contract (an array of rows, or an object holding
one under ``data``, ``results``, ``items``, ``records`` or ``list``) is described
with ``DataBinding`` in :doc:`../buml_language/model_types/gui`. Tables, maps and
forms always use the CRUD list.

MapBlock
^^^^^^^^

Interactive multi-layer map powered by `Leaflet <https://leafletjs.com/>`_ (used
directly, no wrapper library) with OpenStreetMap tiles (no API key required).
Each ``MapLayer`` on the metamodel ``Map`` component produces one rendered layer
in the generated output.  Popup labels come from database rows and are always
HTML-escaped.  Supported layer types:

- **points** — ``L.marker`` + popup per row (lat/lng columns required).
- **geojson** — ``L.geoJSON`` (geometry column required).
- **choropleth** — ``L.geoJSON`` with a value-driven fill colour + auto legend
  (geometry + value columns required; degrades to plain GeoJSON with a console
  warning when the value column is absent).
- **heatmap** — ``leaflet.heat`` heat layer (lat/lng columns required; weight
  column optional).

The generated ``MapBlock.tsx`` loops over the ``layers`` prop and dispatches to the
correct per-type renderer.  Each renderer is preceded by a section-comment banner
(``// ===== POINTS LAYER =====``, etc.) and extension blocks are left as commented
examples, so the output is self-documenting.  See :ref:`maps` for the full guide.

The following npm packages are automatically added to the generated ``package.json``
when the GUI model contains at least one ``Map`` component:

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Package
     - Version
     - Purpose
   * - ``leaflet``
     - ``^1.9.4``
     - Core Leaflet mapping library (BSD-2-Clause), used directly.
   * - ``leaflet.heat``
     - ``^0.2.0``
     - Heat-map plugin (used when any layer is ``heatmap`` type).
   * - ``@types/leaflet``
     - ``^1.9.12``
     - TypeScript type definitions for Leaflet.
   * - ``@types/leaflet.heat``
     - ``^0.2.4``
     - TypeScript type definitions for leaflet.heat.

Usage
-----

The React Generator is typically used via the Full Web App Generator:

.. code-block:: python

    from besser.generators.web_app import WebAppGenerator
    
    gen = WebAppGenerator(domain_model, gui_model, output_dir="output")
    gen.generate()

Or standalone:

.. code-block:: python

    from besser.generators.react import ReactGenerator
    
    gen = ReactGenerator(domain_model, gui_model, output_dir="frontend")
    gen.generate()

Both generators take an optional ``app_name``: the application's name as its
users see it, shown in the browser tab and the README headings (the web editor
passes the project's name). An editor default (``New_Project``) gives way to the
domain model's name, and a default model name to ``Generated app``. Both also
take ``built_with_besser`` (default ``True``): a small "Built with BESSER" link
at the foot of the app.

Generated Structure
-------------------

.. code-block:: text

   frontend/
   ├── src/
   │   ├── api/
   │   │   └── generated/
   │   │       ├── client.ts
   │   │       └── types.ts
   │   ├── components/
   │   │   ├── table/
   │   │   │   └── TableComponent.tsx
   │   │   ├── charts/
   │   │   ├── runtime/
   │   │   │   ├── TableBlock.tsx
   │   │   │   ├── ChartBlock.tsx
   │   │   │   ├── DataListBlock.tsx
   │   │   │   ├── MetricCardBlock.tsx
   │   │   │   ├── CrudButton.tsx
   │   │   │   ├── FormBlock.tsx
   │   │   │   ├── LookupSelect.tsx
   │   │   │   ├── lookup.ts
   │   │   │   ├── dataVersion.ts
   │   │   │   ├── humanize.ts
   │   │   │   └── MapBlock.tsx
   │   │   ├── InputComponents.tsx
   │   │   └── MethodButton.tsx
   │   ├── contexts/
   │   │   └── TableContext.tsx
   │   ├── pages/
   │   │   └── <PageName>.tsx
   │   ├── App.tsx
   │   ├── design.css
   │   └── index.tsx
   ├── index.html
   ├── vite.config.ts
   ├── package.json
   ├── package-lock.json
   └── tsconfig.json

One ``.tsx`` file is written per page in the GUI model, named after that page
(PascalCase), and ``App.tsx`` wires them into the router. A page whose name is one
the app's code already uses gets the suffix ``Page`` (a page "Routes" is
``RoutesPage.tsx``); its route and title stay as modelled. ``MapBlock.tsx`` is
only emitted when the model contains a ``Map`` component, ``TableBlock.tsx`` and
``components/table/`` only when it contains a table, and
``components/AgentComponent.tsx`` with its ``public/img`` background only when
it contains an agent component.

Dependencies
------------

The app needs Node.js 22 or newer. It is built with Vite 6 and uses React 19, React Router 7
(imported from ``react-router-dom``), Recharts and Tailwind CSS 4; a model with a ``Map``
component adds Leaflet.

``package-lock.json`` is generated with ``package.json``, so ``npm install`` and ``npm ci``
install the same versions on every machine. To add a package, run ``npm install <package>``,
which updates both files. After adding one to ``package.json`` by hand, run ``npm install``:
``npm ci`` refuses a lockfile that does not match. If ``regenerate()`` leaves conflict markers
in ``package-lock.json``, resolve ``package.json`` first and run ``npm install``, which
resolves the lockfile.

*For contributors:* after changing a dependency in
``besser/generators/react/templates/package.json.j2``, run
``python .github/scripts/update_react_lockfile.py`` (it needs npm and network access). It
resolves the app with and without a Map, writes ``package-lock.json.j2`` and fails on a high or
critical ``npm audit`` finding. Run it before a release too: a lockfile keeps its versions until
it is written again, so new fixes reach generated apps only then.

Design stylesheet
-----------------

When the GUI model has a non-empty ``stylesheet`` (see :doc:`../buml_language/model_types/gui`),
it is written verbatim to ``src/design.css`` and imported from ``src/index.tsx``
after ``App``, so the design's class, ``:root``, ``@media`` and ``:hover`` rules
apply to the generated pages and win ties with the components' own CSS. Components
render their ``css_classes`` as ``className``; tables, charts and metric cards
forward it through their runtime blocks to the rendered root element.
Per-element ``Styling`` is still emitted as inline styles, without the chart
palette when it is ``"default"`` (what a pie chart falls back to) and no bar
colour would take its place. Without a stylesheet neither the file nor the
import is generated.

A design is written against the browser's defaults, and the Tailwind reset the
app imports (``index.css``) removes them. ``design.css`` therefore starts with a
block in Tailwind's ``base`` layer that restores, inside the pages, the size and
weight of headings and the look of a plain button. The design's own rules and
utility classes take precedence over it.

Read-Aloud Audio
----------------

A text block whose attributes carry ``data-besser-read-aloud`` (the GUI editor's
*Read text aloud* rule of a user profile) is rendered wrapped in the ``ReadAloud``
runtime component (``src/components/runtime/ReadAloud.tsx``). It adds Play/Pause
and Stop buttons below the text, an AI-voice notice, never starts by itself, and
lets only one text play at a time. Summaries inserted by the GUI personalization
get their own player.

The audio is made **while generating**. For each such block the generator
synthesizes the spoken text through the text-to-speech provider the server is
configured with (:doc:`gui_tts`) and writes it as ``public/audio/<id>.wav``,
where ``<id>`` is a hash of the text, language and provider settings; identical
texts share one file. The page plays it from ``audio/<id>.wav`` under the app's
base URL, so the exported app needs no TTS service at run time. Text that is
bound to data, and labels, headings, forms, tables and code, is not read.

This is the one step of the generator that calls an external service:

- The OpenAI provider's key is the ``openai_api_key`` constructor argument, else
  ``OPENAI_API_KEY``.
- One generation may synthesize at most 128 read-aloud text blocks and 80000
  characters over all its pages (the editor's audio preview allows as much for
  one page). Generators given one ``read_aloud_budget`` (a ``ReadAloudBudget``)
  share that cap. Above it, or when no key is available, the generator raises
  ``ReadAloudAudioError`` (a ``RuntimeError``) and stops.
- The audio is made only with ``ReactGenerator(..., read_aloud_audio=True)``. By
  default it is skipped: the texts are rendered as plain text, with no
  ``ReadAloud`` wrapper and no speech call.

The web editor's backend turns the error into an HTTP 409 and offers to generate
without audio (see :doc:`../web_editor_backend`). ``WebAppGenerator`` takes the
same arguments and passes them on.

Hand-written UI: ``src/extensions.tsx``
---------------------------------------

The generated app loads what the file ``src/extensions.tsx`` exports, so a page, a menu entry, a column
or a link of your own needs no edit of a generated file. The file is yours: the generator does not write
it, ``regenerate`` keeps it, and the app builds without it. It is the frontend's counterpart of the
backend's ``extensions.py`` (see :doc:`backend`); in a ``WebAppGenerator`` output it is
``frontend/src/extensions.tsx``. Every export is optional:

.. code-block:: tsx

   import React from "react";
   import type { Extensions } from "./extensions.runtime";
   import { API_BASE_URL } from "./api/generated/client";

   const Stats: React.FC = () => <h1>Statistics</h1>;

   // Pages of your own, and their entries in the generated menu
   export const routes: Extensions["routes"] = [{ path: "/stats", element: <Stats /> }];
   export const menuLinks: Extensions["menuLinks"] = [{ label: "Stats", to: "/stats" }];

   // By class name: columns, links above the table and row buttons of every table of the class
   export const columns: Extensions["columns"] = {
     Book: [{ label: "Long read", render: (row) => (row.pages > 300 ? "yes" : "no") }],
   };
   export const tableLinks: Extensions["tableLinks"] = {
     Book: [{ label: "Stock report", href: `${API_BASE_URL}/book/report/` }],
   };
   export const rowActions: Extensions["rowActions"] = {
     Book: [{ label: "Archive", onClick: (row) => archive(row.id) }],
   };

   // By page name (its file in src/pages): content added at the end of the page
   export const pageSections: Extensions["pageSections"] = { Books: <p>Updated daily</p> };

``src/extensions.runtime.tsx`` (generated) declares the ``Extensions`` type and reads the file with
``import.meta.glob``, which matches it when it is there and nothing when it is not. Type each export
with ``Extensions["..."]`` as above: that is what lets ``tsc --noEmit`` check its shape, which
``besser apply`` runs with ``vite build`` before the tests (see :doc:`../cli`).

A column is shown after the model's and is never edited or sent; ``menuLinks`` appear in a ``Menu`` of
the GUI model, after its own items (``to`` is a route of the app or a full URL); the key of
``pageSections`` is the name of the page's file in ``src/pages``. A page of yours is shown without the
generated menu. Hand-written code that fails does not take the generated pages down: a page or a section
that throws shows a message in its place, a column whose ``render`` throws shows ``!`` in that cell, and
an export of the wrong shape is ignored. Each is reported in the browser's console.

.. note::

   Projects generated before this file existed had their custom UI in edited pages. Their next
   ``regenerate`` rewrites the first line of every frontend file (it now names this file) and the last
   line of every page: an edit on one of those two lines is reported as a conflict to resolve once.
   The search rules ``besser init`` writes (``.ignore``) do not list the file: Tailwind reads those
   rules when it looks for the classes the pages use.

Trace Links
-----------

After ``generate()``, ``generator.traced_files`` maps each file the generator wrote (path relative to the output
directory) to what it was generated from, for every GUI element that has an ``id``. Each page file
``src/pages/<Page>.tsx`` is generated as a whole from its screen; every component rendered in a page is a line
range (region) of its own, nested in its container's, and ``src/App.tsx`` records the import and the route of
each page as regions of the screen. The other files (the Jinja templates, copied runtime blocks and
assets) are file-level only. The generator writes no per-class files: the classes of the domain model only
appear in the pages through the data bindings of their components, which are not traced separately.

.. note::

   The web editor's GUI converter (``process_gui_diagram``) gives each screen its page id and each component the
   editor's trace records (tables, charts, metric cards, maps, agent components, forms, inputs, buttons, menus) its
   persistent ``attributes.id``, the ids the editor records them by. Text, images, links and layout containers get
   none: they render untraced, inside the region of the traced component that holds them, if any.

Recording traces does not change the generated files; see :doc:`traceable_generator`.
