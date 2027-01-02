React Generator
===============

The frontend of a web application for a :doc:`class diagram <../buml_language/model_types/structural>` and a
:doc:`GUI model <../buml_language/model_types/gui>`, written in `React <https://react.dev/>`_ and TypeScript.

What you get
------------

A project with a page for each screen, components for tables, forms and charts, navigation, and a typed client of the API that
the :doc:`backend` generator writes.

.. code-block:: tsx
    :caption: output/src/pages/Books.tsx

    const Books: React.FC = () => {
      return (
        <div id="Books">
        <TableBlock id="book_table" title="Books" options={{

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.gui import DataBinding, FieldColumn, GUIModel, Module, Screen, Table
    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.react import ReactGenerator

    title = Property(name="title", type=StringType)
    pages = Property(name="pages", type=IntegerType)
    book = Class(name="Book", attributes={title, pages})
    library_model = DomainModel(name="Library", types={book})

    # One screen with a table of the books: their two attributes, and buttons to add, change and delete
    table = Table(name="book_table", title="Books", action_buttons=True,
                  columns=[FieldColumn(label="Title", field=title), FieldColumn(label="Pages", field=pages)],
                  data_binding=DataBinding(domain_concept=book))
    screen = Screen(name="Books", description="Books", is_main_page=True, view_elements={table})
    library_gui = GUIModel(name="LibraryApp", package="org.example.app", versionCode="1", versionName="1.0",
                           description="Books", modules={Module(name="main", screens={screen})})

    ReactGenerator(library_model, library_gui).generate()

Run ``npm install`` and ``npm run dev`` in the ``output`` folder. The pages stay empty until the API answers, so most projects
use the :doc:`full_web_app` generator, which writes both.

The editor offers this generator as a part of **Generate > Web > Web Application**. In a terminal:
``besser generate react model.py -o out``.

Options
-------

- ``model`` and ``gui_model``: the class diagram and the GUI model.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``app_name``: the name people see in the browser tab and the README. Default: the name of the class diagram, or
  ``Generated app`` when it still has the editor's default name.
- ``built_with_besser``: show a small "Built with BESSER" link at the foot of the app. Default: ``True``.
- ``read_aloud_audio``, ``openai_api_key`` and ``read_aloud_budget``: recorded speech for a read-aloud button, described
  below.
- ``accounts``: people sign in before they see the app, for a backend generated with ``accounts``. Default: ``False``. See
  :ref:`backend-accounts`. With a :ref:`login component <gui-login>` they do so on its page, and the backend needs the
  same ``sign_in_providers``; the :doc:`full_web_app` generator sees to both. Without ``accounts`` the component says that
  nobody can sign in here.
- ``list_search`` and ``uniform_responses``: whether the backend is generated with the option of that name, so that the API
  client knows its routes and answers. Default: ``False``.
- ``chats``: by the name of the agent of a chat, why the chat has no agent to talk to; it shows that instead of connecting.
- ``components``: components to write although no page uses them, for code of your own, such as ``["FormBlock"]``. Default:
  none. See :ref:`react-components`.

What it does not do
-------------------

- **Work without the API.** It expects the routes of the :doc:`backend` generator, with every HTTP method.
- **Create screens from your classes.** It needs a GUI model; the editor can make one for you.
- **Sign people in,** unless you turn ``accounts`` on. Without it the pages are open to everyone who can reach them.

Menus that pages share
----------------------

A menu, a header or a footer that several pages show alike becomes one component (``src/components/Navigation.tsx``,
``Header.tsx``, ``Footer.tsx``), and each page uses it: ``<Navigation current="/orders" />``, where ``current`` is the
page whose link is marked. Copies are alike when only their ids, their names in the model or the marked link differ. One
that has other content, another style, an id the design or a link names, or a link to the open record stays in its page.

.. _react-components:

Only what the app uses
----------------------

An app gets the components, chart types, helpers, styles and npm packages that its pages, its shell or your own code
import. The rest of the library stays out. When you generate again into the same folder, your code in it is read too: a
component that ``src/extensions.tsx`` or an edited page imports is written. An import whose path is only known when the
app runs brings the whole library.

To use a component that is not there yet, in a project with a ``besser.toml``:

.. code-block:: console

    besser component add FormBlock

It writes the component with its styles, its npm packages and their lock entries, and adds it to the option ``components``
in ``besser.toml``, so that it stays. Run ``npm install`` afterwards when it brought a package. A second time it changes
nothing, and a wrong name lists the components. In Python, ``add_component("FormBlock")`` of ``besser.cli.component_command``
does the same, and ``ReactGenerator`` and ``WebAppGenerator`` take ``components=["FormBlock"]``.

An app that you generate again in its folder keeps its files, also those that nothing uses (editor downloads merged with
git do not, see :ref:`regenerating-editor-downloads`). To see them, and then to delete them:

.. code-block:: console

    besser component remove-unused
    besser component remove-unused --yes

A file that you edited, and what it imports, stays.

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
- A text wraps, and one longer than three lines ends with "Show more". A table that is still too
  wide scrolls sideways under a line that says so, with the row buttons in view. On a phone
  (up to 640 px) each row is a card with every value beside the name of its column
- Values shown by their attribute's type (``formatValue`` in
  ``runtime/humanize.ts``): a date, datetime or time in the browser's locale,
  a boolean as Yes/No (empty when not set), an enumeration literal as words
  (``inProgress`` reads "In progress"). The cells, column filters and dialog
  selects show the same label; sorting, filtering and the API keep the raw value
- ``Column.format`` shows a column as a number, an amount in the currency of the GUI
  model, a percentage (25 is 25 %), a coloured badge, a link (``http``, ``https`` and
  ``mailto`` addresses only) or a picture
- The result of a formula column (``ExpressionColumn``, such as ``price * quantity``),
  empty when a value is missing. The formula is read, never run as code
- A search box when there is more than one page of rows (``Table.searchable``). It finds a
  number as shown and as typed: ``1393`` finds "$1,393.00"
- A list opens with its first 200 records and the number of all: the next ones are loaded as somebody
  pages on, and all of them by a search, a filter, an order or the CSV file. A table that starts with a filter or an
  order, or shows the records related to the open one, reads all of its records at once
- A table that has its rows keeps them when they cannot be loaded again, and so does a dialog that is open, with
  what was typed in it
- A start order (``sort_field``, ``sort_direction``) and a click on a row that opens its
  record page (``row_screen``)
- On a record page, ``DataBinding.context_end`` keeps only the records related to the
  open one. A record added there is related to it, also when only the open record knows the
  relation (a one-way association: the app links the two after saving the new one). When it could
  not be linked, the table has no Add button and the generator logs a warning. A row of a many-to-many
  relation is taken off the list, not deleted. A table of an association class shows the
  links of the open record with their own fields (the grade of an enrollment). A relation to
  one record (the library of a book) has an Add button only while it is empty, and the tables
  of a record that does not exist are left out
- When the records cannot be loaded, the title stays and a button tries again
- An empty table says what to add first: when a new record needs a record of another class (a required end
  that cannot wait) and that class has no records yet, the table names it, as a link to the first other
  page with a table that adds its records, or those of a subclass when no page adds them (``"listPath"``
  and ``"listEntity"``, the class added there, of the form column). Without such a page it is named without a link.
  The record a page is open for does not count, and a class that cannot be read is taken as one that has records. On the page of a
  record, an empty table of related records is called by its title ("No led teams yet.")
- Pagination
- Colours from the theme's ``--ds-*`` variables of the design's stylesheet, also in the
  dialogs and the column filters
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
- A ``float`` attribute with a ``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) is also bound by what its
  ``DECIMAL`` column holds (a ``precision`` of 5 and a ``scale`` of 2 give -999.99 to 999.99), and its input steps by
  one unit of the scale (``"step"`` of ``"0.01"`` in ``formColumns``): the browser names the nearest values for
  ``19.999`` before the request is sent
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
  A row is selected with Enter or Space as well as with a click. Where a click
  opens the record's page and a button (update, delete or an instance method) needs a
  selected row of the table, the rows start with a radio button to select them
- Support for all relationship types (1:1, 1:N, N:M)
- Lookup fields for related entities; the Add/Edit dialog offers only the
  relationships the backend ``<Entity>Create`` schema accepts (the same rule
  as the Pydantic generator), so the non-owning side of a 1:1 association
  has no field whose value the backend would drop. A related record is named by
  the attribute of the table's first column of that relation, a date as a person reads it; one whose
  value there is empty is named by its key (``ID: 101``).
  One record is chosen in a dropdown, which with more than ten choices is searched by typing
  (``runtime/SearchSelect.tsx``); several are ticked in a list. A mandatory end that is
  not navigable is asked for when the class stores it, since the backend refuses a record without it
- Display-only form fields: a ``formColumns`` entry with ``"readOnly": true``
  is shown in the Add/Edit dialog but cannot be edited, is not validated as
  required, and is left out of the POST/PUT body (the server owns the value). An
  entry with ``"fixed": true`` is asked for in the Add dialog and only shown in the
  Edit dialog: the key of a record, a password and the two records an association
  class joins, which the backend's update never changes. An edit form shows these too
- An optional yes/no that nobody answered stays empty when another field of its row is changed in the table
- An edit form of a class also works on the page of a record of its subclass: a form of Person on the page of a Student
- The binding's filter (``DataBinding.filter_expression``) applied to the rows,
  as charts and metric cards apply it, also after a write reloads them. A text
  filter joins conditions with ``and`` and ``or`` (``and`` binds closer), and
  parentheses group them; there is no ``not`` in front of a condition. A condition on a to-many relation (``tags.title = 'urgent'``) holds when any
  related record matches, and ``!=`` when none does. Times are compared with or
  without their seconds. A date can be compared with ``today``, and with a day so many
  days before or after it: ``due_on < 'today'`` (overdue), ``starts_on >= 'today' and
  starts_on <= 'today+7'`` (the next seven days), ``paid_on >= 'today-30'``. The day is the
  one of the calendar where the app is used, taken each time the rows are filtered (a page left
  open over midnight follows once its records are loaded again, by a write in the app or a
  reload); a text
  attribute that holds the word ``today`` is still compared as text. A date with a time is
  compared with a day, relative or fixed, as with the whole day: it *is* that day from
  midnight to midnight local time, and is *after* it from the next midnight on
- Opt-in options a page can pass in ``options``: ``rowLink`` (a route a row
  click opens, each ``{field}`` replaced by the row's value), ``initialFilters``
  (column filter values to start with), ``emptyText`` (the empty state's text)
  ``rowActions`` (``[{label, onClick(row)}]``, extra buttons per row) and ``canCreate``
  (``false`` hides the Add button; generated for a table of an abstract class, whose
  objects the backend creates as one of its subclasses). A
  table that sets none renders as before.
- A click on a row opens the page of its record when the table has a
  ``row_screen`` whose ``record_class`` is set
- What the backend cannot store is not offered. The table of an abstract class
  has no Add button (its records are made as one of its subclasses). When the ids of its
  subclasses can repeat, every request and address names the subclass too
  (``PUT /person/1/?type=staff``, ``recordQuery`` in ``runtime/recordPath.ts``). A related record that
  already belongs to exactly one other record (the lines of an order) is not in
  the form of the other side, where choosing it would take it away from its owner
- An optional field left empty, also one of an association class, is sent as
  ``null``

Record pages
^^^^^^^^^^^^

A ``Screen`` with a ``record_class`` shows one record. Its route takes the key of
the record (``/order/:id``, one part per key of an association class), and
``RecordProvider`` (``runtime/recordContext.tsx``) loads that record for every
component of the page, again after each write. ``useRecord()`` returns
``{cls, id, record, status}`` in ``src/extensions.tsx`` too; ``status`` is
``loading``, ``ready``, ``missing``, ``several`` or ``error``, and ``none`` on any other page. The app never starts on such a page.

A button, a link or an entry of a menu to a record page opens it with the open record when both pages
show the same class (an "Edit" page of an order). Anywhere else no record is known: it does nothing,
and the generator logs a warning.

``RecordDetails`` shows the fields of the open record under a heading that names
it (its name or title, else what labels it in a choice; a link of an association class is
headed by the class and starts with the two records it joins). Without ``fields`` it shows
all of them but passwords: names and the email first; pictures, links, creation and
update time and ``id`` last. A related record is a link when a record page shows its class.
Each record page asks the detailed list of its class for its own record (``ids``), because the
answer for one id has no related records; the page of a link of an association class, which has two keys,
loads the whole list.
When several subclasses have the id in the address and it names none (``/person/1`` without
``?type=staff``), the page says so and ``status`` is ``several``.

Card list
^^^^^^^^^

A ``DataList`` with a ``data_binding`` becomes a ``CardListBlock``: each record as a card
or as a row, with its title, the text below it, a badge and a picture. Filter, start
order, related records and the click that opens a record work as in a table. With
``DataList.searchable`` the list has a search box above its records: it looks in the title,
the text below it and the badge as the cards show them (the search of the tables), and says
when no record matches.

MethodButton
^^^^^^^^^^^^

Executes class and instance methods. The button shows the label set on it, or the
method's name made readable: ``decrease_stock`` shows as "Decrease stock". It has:

- Parameter input modal for methods with parameters, each labelled by its
  name made readable (``min_pages`` shows as "Min pages"), as in the table dialog
- Automatic type handling (int, float, bool, string, date, time)
- An instance method runs on the row selected in its table, addressed by the
  class's key (its ``is_id`` attribute, else ``id``). Until a row is selected the
  button is dimmed and says so. Without a table it runs on the record its page
  shows, or asks for the record in the dialog; a parameter typed by a
  class is chosen from that class's records and sent as their key. A method
  without ``self`` needs no row
- A refused request in a plain sentence (``runtime/errorText.ts``, as in tables and forms); a
  method modeled without an implementation (the backend answers 501) shows "This action is not
  available yet."
- Modal stays open on error for retry, and keeps what was entered when it is closed. As in the table's dialog,
  Escape closes it, Tab stays inside and the button gets the focus back (``runtime/useDialog.ts``)
- An empty number, date, time or duration is left out of the request, not sent as 0. A duration is typed as
  ``1:30:00`` or as a number of seconds. A yes/no parameter always sends what its box shows
- A reload of the data shown on the page after execution (see `Data refresh`_)

CrudButton
^^^^^^^^^^

A ``Button`` whose ``actionType`` is ``Create``, ``Update`` or ``Delete``
acts through the table bound to its entity, reusing that table's dialog,
endpoint and selected row:

- **Create** opens the table's Add dialog (POST ``/<entity>/``).
- **Update** opens the Edit dialog on the table's selected row (PUT).
- **Delete** deletes the selected row (DELETE), always after a confirmation prompt that names it: the
  button's own question when ``confirmation_required`` is set, otherwise the question of the row's delete icon.

The table is the button's ``instance_source`` or, failing that, the table
bound to the button's ``entity_class`` on the same screen. A create button
with no such table on its screen navigates to the first screen that has one
(a record page is left out: it opens only for a record) and opens its dialog there. Update and delete report "Select a row in the
table first" when nothing is selected; the confirmation prompt comes only once
the action can run. A delete button with no bound table, on the page of one record of its
class (or of a subclass), deletes that record after the question and goes back to the page before; when the record page
was opened by its address, to the first page with a table of the class, or without one to the start page. Any other
CRUD button with no bound table is rendered as a plain button, which the log names.

A button of a web editor project that names a table which is not on its page (the table was deleted or
replaced; for a create button: is on no page) is read as a button without an ``instance_source``, with a
warning in the log.

FormBlock
^^^^^^^^^

A ``Form`` is rendered as a ``FormBlock`` around its content: headings, columns and
buttons stay where they were drawn, each input with its label, and ``<FormSubmit />``
is the submit button (below the content when the form has none). A form without a class
says, when it is submitted, that it is not connected to data.

Submitting a form bound to a class (``Form.data_binding``) POSTs ``/<class>/`` with the
value of every input bound to an attribute (typed from the attribute; an empty field is
left out so the backend applies its default; a group of checkboxes or a multi-select
sends every choice; a file input sends the name of the file, because the app stores no files).
A number is sent as it was typed; a text that is no number (``1,5``, ``12 000``) is sent as it is, so that
the backend names the field instead of a cut number being saved. In a web editor project, a plain
``<input>`` without a ``type`` gets the control of its attribute: a number field, a date, time or date and
time picker, a tick box, or the values of its enumeration; an input that names a ``type`` keeps it.
Only the submit button and Enter in an input save the form, not a method button, a table or a chat
inside it. An error names the fields by their labels. After a success the
form opens its ``success_screen``, or shows its ``success_message`` (else "Book saved.")
and starts again from its defaults. When that screen is the record page of the form's class,
it opens the record just saved.

An input is required when it says so or when its attribute is mandatory without a
default (a yes/no field never is), and it shows the attribute's default. A yes/no field that is not ticked in the
design starts from that default too, so where the class says yes it starts ticked. A required group of checkboxes
needs at least one tick. Its rows,
length, range, step and accepted file types come from the model; without a step a
decimal attribute takes any decimal, or hundredths when its ``scale`` is 2 and it is no larger than its column holds. A colour stays empty until one is chosen.

A form that creates a record and has no input for an attribute a new record is refused without (mandatory,
without a default, not filled by the server) gets one, below the inputs that were drawn, with the control of
the attribute's type; the log names each. A mandatory relation gets its choice of records in the same way.

A form of mode ``edit`` changes the record its page shows (``useRecord`` of
``runtime/recordContext.tsx``): it opens with the values of the record and PUTs
``/<class>/{id}/``. PUT replaces the record, so the form sends the attributes and to-one
relations it does not show back unchanged, and says so when there is no record to change.
The same holds for an input the user did not touch: the form compares what each control submits
with what it submitted at the start, and sends the stored value for an equal one. A control cannot
always show what is stored (a file, a slider without a value, a choice that is no longer in the list).

A mandatory link that can wait (see :ref:`links that can wait <links-that-can-wait>`) is marked "can be added later"
in a form that adds a record and in one that changes a record without it; once the record has the link, the form asks
for one. A form in which the design has no input for a missing link says so in a line above its button ("Still to add:
booking."). After a save the message names the links the record still misses, also after a ``success_message``.

A new record often needs related records (an order line must reference its order, a book
needs an author). For each such association end that no input of the form supplies, a new
record's form gets a ``LookupSelect``: the dropdown of the related class's records that sends
the chosen record's key (the one of the dialog, with its search), or a ``LookupMultiSelect`` for an end to many records. An input
or select named after an association end (its ``name`` or ``data-field-name``) is rendered
the same way. They read their options the way the table's Add/Edit dialog does
(``runtime/lookup.ts``). The links of an association class are left to that dialog.

The default look of labels, controls and the submit button is in the ``components`` layer of
``src/index.css`` (``.bsr-field``, ``.bsr-label``, ``.bsr-control``, ``.bsr-submit``) and
follows the colours of the design; any class or style of the design takes precedence.
An input block of the web editor that stands outside a form looks the same, with its label.

Navigation
^^^^^^^^^^

A ``Link`` or ``MenuItem`` whose URL is the route of one of the GUI's own screens
is opened through the router, so the app is not reloaded; any other URL, and a
link with ``target="_blank"``, stays a plain anchor. When the GUI comes from the
web editor, a link names its page by a ``data-navigate-to`` attribute or by a
site-relative ``href`` matching the page's route, name or id. A link with neither
opens the page its label names. Without such a page, or with an address that is not
``http``, ``https``, ``mailto``, ``tel`` or relative, it is generated without ``href``
and the generator logs a warning.

A ``Button`` that navigates to a ``target_url`` opens that address, and one with a
confirmation message asks for confirmation first. Its ``content``, such as an icon
and words, is shown instead of its ``label``; the submit button of a ``Form``
shows its ``label``.

A ``<nav>`` bar's fixed ``height`` is generated as its ``min-height``, except for a
bar that scrolls inside its height (an ``overflow`` other than ``visible``), one
positioned ``fixed`` or ``absolute``, and one of height 0. On a screen
640 px wide or narrower, the bar and its direct children wrap their items onto
more lines (``src/index.css``), so its links stay on the screen and the bar grows
to fit them. The rule is in the ``base`` layer: any rule of the design, such as
a tab strip that scrolls sideways on a phone, takes precedence.

On such a screen a menu of three or more links is folded behind a button with the name
"Menu" (``runtime/MenuButton.tsx``). It opens with a click, Enter or Space and closes with
Escape or when a page is chosen. ``menu_button.py`` says which elements are menus.

Embedded content without an address is left out of the page, with a warning in the log.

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
  is the key of its values in the chart data. A line, bar or radar chart whose only
  series still has the name of a new one ("Series 1") has no legend, and its
  tooltip names the field the numbers come from, or "Number of records"
- Aggregation: a series groups the records by its label field and shows one
  value per group (``count``, ``sum``, ``avg``, ``min``, ``max``, ``median``,
  ``first``, ``last``). Without an ``aggregation`` it sums its value field, or
  counts the records when it has none. A path through a to-many relation
  (``products.price``) reads every related record
- Dates and numbers are drawn in order. ``group_by`` puts date labels together
  per ``day``, ``week``, ``month`` or ``year`` (a label that is no date is left as it
  is, with a warning); dates whose records are counted
  are grouped by day without it, and a line chart shows the periods in between
  (0 for a count or a sum; the line of an average, minimum... passes over them)
- Labels are written as in a table: an enumeration literal ``in_progress`` as
  "In progress", a date in the format of the browser and a week in its language
- Colours: a series keeps the colour of the model. One without a colour takes the main
  colour of the theme (``--ds-primary``), also in a project of the editor that holds one
  the editor used to store on every new chart (such as ``#3498db``); the next ones
  take colours that suit the theme's cards and differ as much as possible from each
  other, also for colour-blind people (``charts/chartColors.ts``)
- Pie and radial bar charts give each label its own colour: those of the palette of
  the first series (``Styling.color.color_palette``), else its colour, and for the
  labels beyond them further colours as above. No colour is used twice for up to 24
  labels
- Labels wrap, lean or, where a chart has no room left, end in "…", by the width of
  the chart, so that they stay readable on a phone. The legend stands outside of the
  drawing
- The texts, axes, grid and tooltip take the colours of the theme (the ``--ds-*``
  variables of the design), except a ``grid_color`` other than the default
- A chart without records shows "No data yet", one that could not load them
  "Could not load data" with a *Retry* button, and one without a data source
  "No data source connected"
- Endpoint: a series (or the chart's own binding) whose binding has an
  ``endpoint`` fetches it instead of the class's CRUD list (``/<class>/``), as
  written: a relative path is resolved against ``VITE_API_URL``, and a filter
  applies to the rows it returns instead of becoming query parameters

Metric cards (``MetricCardBlock``) show their binding's ``aggregation`` over all
records; without one, the sum of the bound field, or the number of records when
no field is bound. A card without a value, such as the average of no records or
one whose data could not be loaded, shows a dash. A number too long for a narrow card
gets smaller instead of breaking. Numbers keep up to two decimals,
and amounts are written in ``GUIModel.currency``. The card takes the colours, corners and
font of the theme, except a ``value_color`` other than the default. No trend is computed: ``show_trend``, ``positive_color`` and
``negative_color`` are carried in the page's metric data but draw nothing, and
``MetricCardComponent`` takes no trend properties. A card whose binding has an ``endpoint`` fetches it instead
of the CRUD list, and applies the binding's filter to the rows it returns. The response contract (an array of rows, or an object holding
one under ``data``, ``results``, ``items``, ``records`` or ``list``) is described
with ``DataBinding`` in :doc:`../buml_language/model_types/gui`. Tables, maps and
forms always use the CRUD list.

On a record page, a metric card or a chart series whose binding has a ``context_end`` is
about the records of the open record only: the total of this order's lines, the tasks of this
project by status. They are found as a table of the page finds them (``runtime/useRecords.ts``),
then the binding's filter is applied; until the page knows its record, nothing is counted.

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
   │   │   │   ├── CardListBlock.tsx
   │   │   │   ├── DataListBlock.tsx
   │   │   │   ├── FieldValue.tsx
   │   │   │   ├── MetricCardBlock.tsx
   │   │   │   ├── CrudButton.tsx
   │   │   │   ├── crudQuestion.ts
   │   │   │   ├── FormBlock.tsx
   │   │   │   ├── formData.ts
   │   │   │   ├── recordContext.tsx
   │   │   │   ├── LookupSelect.tsx
   │   │   │   ├── lookup.ts
   │   │   │   ├── dataVersion.ts
   │   │   │   ├── humanize.ts
   │   │   │   ├── formula.ts
   │   │   │   ├── useRecords.ts
   │   │   │   └── MapBlock.tsx
   │   │   ├── InputComponents.tsx
   │   │   └── MethodButton.tsx
   │   ├── contexts/
   │   │   └── TableContext.tsx
   │   ├── pages/
   │   │   └── <PageName>.tsx
   │   ├── App.tsx
   │   ├── fonts/
   │   ├── design.css
   │   ├── index.css
   │   └── index.tsx
   ├── index.html
   ├── vite.config.ts
   ├── package.json
   ├── package-lock.json
   └── tsconfig.json

One ``.tsx`` file is written per page in the GUI model, named after that page
(PascalCase), and ``App.tsx`` wires them into the router. A page whose name is one
the app's code already uses gets the suffix ``Page`` (a page "Routes" is
``RoutesPage.tsx``); its route and title stay as modelled. Of ``components/`` and
``contexts/`` an app holds the files it uses (:ref:`react-components`), and ``fonts/`` is there only when a style
names the typeface Inter or Fraunces (the two the web editor ships).

Dependencies
------------

The app needs Node.js 22 or newer. It is built with Vite 6 and uses React 19, React Router 7
(imported from ``react-router-dom``) and Tailwind CSS 4; charts add Recharts, and a ``Map``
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
resolves all packages, writes ``package-lock.json.j2``, from which an app gets the entries it needs, and fails on a high or
critical ``npm audit`` finding. Run it before a release too: a lockfile keeps its versions until
it is written again, so new fixes reach generated apps only then.

Design stylesheet
-----------------

The styles of the pages are written to ``src/design.css``, which ``src/index.tsx``
imports after ``App``. It holds one ``#id`` rule per styled element (its ``Styling``),
then the GUI model's ``stylesheet`` as it is (see
:doc:`../buml_language/model_types/gui`). Element styles are rules, not inline
styles, so that the ``:hover`` and ``@media`` rules of the same element can change
them. Data components (tables, charts, metric cards) still take theirs as a
``styles`` prop, without the chart palette when it is ``"default"`` and no bar
colour would take its place. The design's class, ``:root``, ``@media`` and ``:hover`` rules
apply to the generated pages and win ties with the components' own CSS. Components
render their ``css_classes`` as ``className``; tables, charts and metric cards
forward it through their runtime blocks to the rendered root element.
Without styles neither the file nor the import is generated.

Inputs, labels and the chat with an agent read the ``--ds-*`` variables of the design's ``:root`` rule (its theme),
each with a default for a design without them.

A design is written against the browser's defaults, and the Tailwind reset the
app imports removes them. ``src/index.css`` therefore restores them inside the
pages, in Tailwind's ``base`` layer: headings, paragraphs, lists and plain buttons
look as on the editor's canvas, which loads the same base. The design's own rules
and utility classes take precedence over it. The data components (tables, charts,
forms; class ``bsr-runtime``) keep the reset.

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

   // By page name (its file in src/pages): content under the menu, above the page's own, and at the end of the page
   export const pageTops: Extensions["pageTops"] = { Books: <p>Closed on Monday</p> };
   export const pageSections: Extensions["pageSections"] = { Books: <p>Updated daily</p> };

``src/extensions.runtime.tsx`` (generated) declares the ``Extensions`` type and reads the file with
``import.meta.glob``, which matches it when it is there and nothing when it is not. Type each export
with ``Extensions["..."]`` as above: that is what lets ``tsc --noEmit`` check its shape, which
``besser apply`` runs with ``vite build`` before the tests (see :doc:`../cli`).

A column is shown after the model's and is never edited or sent; ``menuLinks`` appear in a ``Menu`` of
the GUI model, or in a navigation bar or list that holds only links, after its own items (``to`` is a route of the app or a full URL); the key of
``pageTops`` and ``pageSections`` is the name of the page's file in ``src/pages``, made from its title: ``besser info`` shows it
where the screen has another name (``screen Insights (page NumbersOfTheShop)``). A page of yours is shown without the
generated menu. Hand-written code that fails does not take the generated pages down: a page or a section
that throws shows a message in its place, a column whose ``render`` throws shows ``!`` in that cell, and
an export of the wrong shape is ignored. Each is reported in the browser's console.

.. note::

   Projects generated before this file existed had their custom UI in edited pages. Their next
   ``regenerate`` rewrites the first line of every frontend file (it now names this file) and the last
   line of every page: an edit on one of those two lines is reported as a conflict to resolve once.
   A page edited where ``pageTops`` shows, before there was such a place, keeps the edit and does not get
   it: once ``src/extensions.tsx`` uses ``pageTops``, generation names the line to add to that page.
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
