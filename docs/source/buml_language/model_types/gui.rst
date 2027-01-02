GUI model
=========

A GUI model describes the screens of an application and what each one shows: tables, forms, charts, texts and buttons. A
component is bound to a class of the :doc:`structural model <structural>`, so that it shows real records.

**In the web editor you do not have to start from nothing.** When a project has a class diagram and no screens, **Generate >
Web > Web Application** offers **Create screens and generate**: a screen for each class, which you can then change.

Smallest example
----------------

One screen with a table of books, in Python:

.. code-block:: python

    from besser.BUML.metamodel.gui import DataBinding, FieldColumn, GUIModel, Module, Screen, Table
    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType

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

:doc:`../../generators/full_web_app` turns the two models into a running application. ``besser init --kind gui`` writes a larger
example, with two screens and a button between them (see :doc:`../../cli`).

Supported Notations
-------------------

You can create and manipulate GUI models using:

* :doc:`Coding in Python Using the B-UML python library <../model_building/buml_core>`
* :doc:`Web Modeling Editor <../../web_editor>`

Overview
--------

.. image:: ../../img/gui_mm.png
  :width: 800
  :alt: The classes of the GUI metamodel and how they are linked
  :align: center

The classes in green come from the :doc:`structural metamodel <structural>`. The concepts follow the *Interaction Flow Modeling
Language (IFML)*.

A **GUIModel** represents the complete user interface specification of an application.
It is organized into **modules** and **screens**, each describing specific application areas and their visual composition.
Screens contain one or more **view containers**, which define the layout and structure of visual elements.

**1. Structural organization**
The upper level of the metamodel defines the organization of the interface:

- ``GUIModel`` contains multiple ``Modules``
- Each ``Module`` defines several ``Screens``
- Each ``Screen`` hosts one or more ``ViewContainers`` arranged with specific ``Layouts``

**2. Visual composition**
View containers hold collections of ``ViewElements`` that represent visible components such as buttons, menus, forms, lists, images, links, or embedded content.
These elements can be combined and nested to compose complex user interfaces.

**3. Presentation and layout**
Dedicated classes like ``Layout``, ``Position``, and ``Size`` describe how components are arranged and styled.
Enumerations such as ``Alignment``, ``UnitSize``, and ``PositionType`` offer standardized visual options for spacing, orientation, and alignment.

**4. Interaction and behavior**
Interactive elements—such as ``Button``, ``Form``, and ``Menu``, can be linked to application logic or data bindings.
Attributes like ``ButtonType`` and ``ButtonActionType`` define common actions (e.g., *Submit*, *Cancel*, *Navigate*, *Edit*) in a platform-independent way.

Component Types
---------------

The GUI metamodel provides a rich set of view components for building user interfaces:

- **Button**: A clickable control. Configured via ``ButtonType`` (``submit``, ``reset``, ``button``)
  and ``ButtonActionType`` (``navigate``, ``submit``, ``reset``, ``custom``). A button that
  navigates opens its ``targetScreen``, or the web address in ``target_url`` (``http``, ``https``
  or ``mailto``). ``content`` lists what it shows instead of its ``label`` when it holds more than
  text, such as an icon.
- **Text**: A static or dynamic text element for displaying labels, headings, or paragraphs.
- **Image**: Displays an image resource within the interface.
- **InputField**: A data-entry control. Configured via ``InputFieldType`` — see `Input Fields`_ below.
- **Form**: A container that groups related ``InputField`` instances — see `Forms`_ below.
- **Alert**: An inline message banner for status feedback — see `Alert`_ below.
- **LoginComponent**: Where people sign in to the app — see `Sign-in`_ below.
- **Menu** and **MenuItem**: Navigation components for organizing links and actions
  into hierarchical menus.
- **DataList**: Displays a list of named data sources, or the records of a domain model class as
  cards or rows — see `Record Pages`_ below.
- **RecordDetails**: Shows the fields of one record, read-only — see `Record Pages`_ below.
- **Link**: A hyperlink element for navigation between screens or to external URLs.
- **EmbeddedContent**: Embeds external content (e.g., iframes, media players) within a screen.

Input Fields
------------

``InputFieldType`` selects the widget used to capture a value. It covers 29 kinds grouped by
data category: text (``Text``, ``TextArea``, ``RichText``, ``Password``, ``Search``, ``Tags``,
``OTP``, ``Hidden``), formatted text (``Email``, ``URL``, ``Tel``), numeric (``Number``,
``Slider``, ``Spinner``, ``Rating``), boolean (``Checkbox``, ``Toggle``), selection
(``Dropdown``, ``RadioGroup``, ``CheckboxGroup``, ``MultiSelect``), date/time (``Date``,
``Time``, ``DateTime``, ``DateRange``), file (``File``, ``ImageUpload``), and ``Color``.
``Range`` is kept as a backward-compatible alias for ``Slider``.

``InputField`` also exposes optional form-metadata attributes: ``label``, ``placeholder``,
``required``, ``default_value``, ``options`` (``list[SelectOption]``), ``min_value``,
``max_value``, ``step``, ``help_text``, ``disabled``, ``readonly``, ``multiple``, ``rows``
(the height of a ``TextArea``), and ``accept`` (the file types a ``File`` input takes).
All default to ``None`` / ``False`` / ``""`` so existing code is unaffected.

``SelectOption`` (``label: str``, ``value: str``) provides the individual choices for
``Dropdown``, ``RadioGroup``, ``CheckboxGroup``, and ``MultiSelect`` fields.

Forms
-----

``Form`` gains five new optional attributes alongside the existing ``inputFields``:
``title`` (heading above the form), ``submit_label`` (default ``"Submit"``),
``show_cancel`` / ``cancel_label`` (optional cancel button), and ``columns`` (1–4
uniform grid layout, default ``1``). All have backward-compatible defaults.

A ``Form`` is a ``ViewContainer``: ``view_elements`` is its content as it is drawn (headings,
columns, buttons and the inputs in their places), and ``inputFields`` is every input of the
form, however deep. A form without ``view_elements`` shows its inputs one below the other.
The button that submits the form has the ``actionType`` ``ButtonActionType.SubmitForm``.

A form that creates records of a class carries a ``data_binding``
(``DataBinding(domain_concept=<Class>)``), and each of its ``InputField``\ s a
``DataBinding`` whose ``data_field`` is the attribute it edits. When the
editor's form is processed, the class comes from the form's ``data-source``
(class id or name) or, without one, from the input names when they are all
attributes of exactly one class and supply every attribute a new record of it
requires (so a lookup form is not bound); a ``<label>`` becomes its input's ``label``.
The submit button is the button of type ``submit``, else the first one that does nothing
else (a *Cancel* that opens a page does not submit); its text is the ``submit_label``.
In a form with a class, an input edits the attribute or the related records it is named
after, else those its label names; the converter warns about an input that matches
neither, because its value is not saved. An input inside a
``<label>`` (or another text element) is kept and labelled with that text. When
the inputs do not name one class together, the class is inferred from the
inputs outside labels, so a consent checkbox or a "remember me" switch does not
unbind the form; an input that edits no attribute is not sent.

The ``<input type="radio">`` buttons of a form that share a ``name`` become one
``RadioGroup`` field: one ``SelectOption`` per button in document order (its
``value``, else its label, shown with its label; ``data-options`` on a button
are its options), each value once, ``required`` when any button is, and
captioned by the label before the group. A ``<select>`` without
``data-options`` takes its options from its ``<option>`` children (the
``value``, else the text, shown with the text); a blank or disabled option is
not a choice. When a radio group or dropdown is bound to an enumeration
attribute, its option values are the enumeration's literals (matched by name,
ignoring case, else by the label); options matching no literal are dropped,
and a field left without options offers every literal. The checked radio button is
the group's ``default_value``; a pre-selected ``<option>`` is not kept, and a
``<select multiple>`` stays a ``Dropdown``. Exported back to the editor, a
radio group is written as its caption and one labelled radio per option (the
editor's own radio block keeps its shape), and ``data-options`` /
``data-option-labels`` hold the option values and labels, as a JSON list when
one of them contains a comma.

``mode`` is ``"create"`` (default: a submit adds a record) or ``"edit"`` (the form
changes the open record of its page, see `Record Pages`_). After a successful submit,
``success_message`` is the text to show and ``success_screen`` the ``Screen`` to open;
both are optional. A record page as ``success_screen`` has to show the class of the form (it opens the
record just saved) or the record that is open already.

The React generator
renders a bound form as a ``FormBlock`` that saves to ``/<class>/`` (see
:doc:`../../generators/react`).

Record Pages
------------

A ``Screen`` with a ``record_class`` shows **one** record of that class. Its address is its
``route_path`` followed by the key of the record (``/book/:id``). Because it needs a record
to show, it is not a start page: when the editor's project marks a record page as the start
page, the first other page is used.

In this sample ``author`` and ``book`` are classes of the structural model, ``name``, ``title``, ``price`` and ``cover`` their
attributes, and ``books`` an association end:

.. code-block:: python

    from besser.BUML.metamodel.gui import DataBinding, DataList, RecordDetails, Screen
    from besser.BUML.metamodel.gui.dashboard import FieldColumn, Table

    # Author (name) 1 -- 0..* Book (title, price, cover); the end at Book is called "books"
    author_page = Screen(
        name="AuthorPage", description="Author", record_class=author,
        view_elements={
            RecordDetails(name="details", data_binding=DataBinding(domain_concept=author), fields=[name]),
            DataList(
                name="books_of_author", layout="cards", title_field=title, image_field=cover,
                sort_field=price, sort_direction="desc",
                data_binding=DataBinding(domain_concept=book, context_end=books),
            ),
        },
    )
    authors = Table(
        name="authors", data_binding=DataBinding(domain_concept=author),
        columns=[FieldColumn("Name", name)], row_screen=author_page, sort_field=name,
    )

- ``DataBinding.context_end`` is the association end that leads from the ``record_class`` of
  the page to the class of the binding: only the records related to the open record are shown.
  When the binding shows an association class (``Enrollment``), it is the end that leads to the
  other record of its links (``courses``, on the page of a student). The binding of a
  ``MetricCard`` and of a chart ``Series`` takes it too: the number of books of the open author,
  or his books per genre. In the editor JSON it is the ``context-end`` attribute of the table,
  card list, metric card or chart (a chart's applies to each of its series); without it, all
  records are shown, as before.
- ``RecordDetails.fields`` lists attributes and association ends in the order they are shown;
  an empty list means every attribute of the class but passwords, and each single related record.
- ``DataList`` with a ``data_binding`` shows records: ``layout`` is ``"cards"`` (default) or
  ``"list"``, and ``title_field``, ``subtitle_field``, ``badge_field`` and ``image_field`` name
  the attributes shown.
- ``DataList.searchable`` (default ``False``) gives the records a search box, which looks in the
  title, the text below it and the badge (``searchable`` in the editor JSON).
- ``row_screen`` (``Table`` and ``DataList``) is the record page a click on a record opens.
  ``sort_field`` and ``sort_direction`` (``"asc"``, the default, or ``"desc"``) are the first sort.
- ``Table.searchable`` (default ``True``) says whether the table has a search box.

All of it is kept by an export to Python and an import into the editor.

Alert
-----

``Alert`` is a ``ViewComponent`` for a status message inside a page, for example beside a form. It carries ``content: str``,
``severity: AlertSeverity`` (``Info`` | ``Success`` | ``Warning`` | ``Error``),
an optional ``title``, and a ``dismissible`` flag.

.. _gui-login:

Sign-in
-------

A ``LoginComponent`` is the place on a page where people sign in. An app with one on any of its pages asks for a
signed-in person on **all** of them: whoever is signed out sees only the pages with the component. On those, everything
that reads or saves records (a table, a chart, a bound form, a section of ``src/extensions.tsx``) appears after signing in.

.. code-block:: python

    from besser.BUML.metamodel.gui import Screen
    from besser.BUML.metamodel.gui.dashboard import LoginComponent

    welcome = Screen(name="Welcome", description="Welcome", view_elements={
        LoginComponent("sign_in", providers=["google", "microsoft"], title="Members"),
    })

- ``providers``: which of ``"google"`` and ``"microsoft"`` people can choose, beside a user name and a password. Default:
  none.
- ``password``: whether the form for the user name and the password is open from the start. Default: ``True``. With
  ``False`` a small button opens it: the first account is always made with a user name and a password.
- ``title``: the heading. Default: "Sign in"; ``""`` shows none.

The client ids and secrets of the providers are **not** part of the model. The generated app reads them from its
environment, and shows no button for a provider that lacks them: see :ref:`backend-providers`.

The :doc:`full web app <../../generators/full_web_app>` generator turns its ``accounts`` on by itself when the GUI model
has the component. Pages generated alone with the :doc:`React generator <../../generators/react>` say in its place that
the app has no backend to sign in to. Django and Flutter leave it out, with a warning. In the GrapesJS project of the
web editor it is a component of the type ``login`` with the attributes ``data-providers`` (a list with commas),
``data-password`` (``true`` or ``false``) and ``data-title``.

Dashboard Components
--------------------

For data visualization and dashboard-style interfaces, the metamodel includes:

- **LineChart**, **BarChart**, **PieChart**, **RadarChart**, **RadialBarChart**: Chart
  components for visualizing data series in various formats.
- **Table**: A tabular data display with support for typed columns:

  - ``Column``: A basic table column.
  - ``FieldColumn``: A column bound to a specific class attribute.
  - ``LookupColumn``: A column that resolves values through an association.
  - ``ExpressionColumn``: A column computed from an expression.

  Every column has a ``format``: ``"auto"`` (default, from the attribute's type), ``"number"``,
  ``"currency"``, ``"percent"``, ``"badge"``, ``"link"`` or ``"image"``. Amounts are shown in
  ``GUIModel.currency``, a three-letter ISO 4217 code (default ``"USD"``).

- **Map**: An interactive multi-layer map backed by `OpenStreetMap <https://www.openstreetmap.org/>`_
  via the Leaflet library. Supports static and data-bound layers of types: ``points``,
  ``geojson``, ``choropleth``, ``heatmap`` — see `Map Component`_ below and :ref:`maps`.

- **AgentComponent**: A component that integrates a BESSER Agent Framework (BAF) agent
  into the user interface, enabling conversational or AI-driven interactions.
  ``agent_title`` is the heading of the chat. A chat without one, or with the editor's default
  ``BESSER Agent``, shows the name of its agent when the app has more than one chat.

A ``MetricCard``'s or a chart ``Series``' ``DataBinding`` may carry an optional
``aggregation`` (a ``DataAggregation``: ``SUM``, ``AVG``, ``COUNT``, ``MIN``,
``MAX``, ``MEDIAN``, ``FIRST``, ``LAST``; the names ``"sum"``, ``"avg"``,
``"count"``, ``"min"``, ``"max"`` are accepted too). A metric card shows the
aggregation of its ``data_field`` over all records; a chart series groups the
records by its ``label_field`` and aggregates each group. In the editor JSON it
is the ``aggregation`` attribute of the metric card, of a chart series, or of
the chart (for all its series).

``DataBinding.filter_expression`` keeps only the records that meet its conditions, joined with
``and``: ``status = 'open' and total > 100``. The value of a condition on a date or date-time
attribute may be ``today``, ``today-7`` or ``today+30`` instead of a fixed date: the day so many
days from the day the app is used (``due_on < 'today'``). It holds for every component that has
a filter: tables, card lists, metric cards and chart series.

A series whose ``label_field`` is a date may set ``group_by`` on its binding to
``"day"``, ``"week"``, ``"month"`` or ``"year"`` (``group-by`` in the editor JSON).
The colours of the labels of a pie or radial bar chart are the comma-separated
``color_palette`` of the ``Color`` in the first series' ``Styling`` (``palette``, a
list, in the editor JSON). A palette may be shorter than the number of labels, and a
series needs no colour at all: the theme gives the others. ``color-chosen`` beside the
``color`` of a series in the editor JSON says that a colour the editor used to give every
new chart (such as ``#3498db``) was chosen; without it such a colour is left out.

By default a chart or metric card reads the CRUD list of its class
(``GET /<class>/``), so it downloads every record and aggregates in the browser.
A ``DataBinding`` may instead name an ``endpoint`` to read from, for example an
analytics route of the generated backend that returns the figures already
aggregated. Here ``sale`` is a class, ``region`` and ``amount`` two of its attributes:

.. code-block:: python

    from besser.BUML.metamodel.gui.binding import DataBinding
    from besser.BUML.metamodel.gui.dashboard import BarChart, Series

    chart = BarChart(name="revenue_by_region", title="Revenue by region")
    chart.series = [Series(
        name="revenue", label="Revenue", styling=None,
        data_binding=DataBinding(
            domain_concept=sale, label_field=region, data_field=amount,
            endpoint="/stats/revenue?year=2025&by=region",
        ),
    )]

- **Form.** A path on the generated backend, starting with ``/`` (it may carry a
  query string, but not start with ``//``), or an absolute ``http://`` /
  ``https://`` URL with a host; no spaces, control characters or invisible format
  characters. Anything else raises ``ValueError``; an empty string means no
  endpoint. The editor import adds a missing leading ``/`` and drops an invalid
  value with a warning instead of failing.
- **Response.** A JSON array of row objects, or an object holding the array
  under ``data``, ``results``, ``items``, ``records`` or ``list`` (else under its
  first array-valued key). Each row carries the binding's ``label_field`` and
  ``data_field``: as attributes of ``domain_concept``, or, when the endpoint
  returns other fields, as ``label_field_path`` / ``data_field_path``
  (``"period"``, ``"measure.value"``).
- **Fetched as written.** The generated app sends no query parameters of its own
  to an endpoint (no ``detailed`` flag, no ``/search/`` route: those belong to the
  CRUD API). The binding's ``aggregation`` and ``filter_expression`` apply to the
  rows it returns, on a chart series, a chart's own binding and a metric card.
- **Where it applies.** Chart series, a chart's own binding and metric cards.
  Tables, maps and forms ignore it (with a warning at generation, and the editor
  import does not read it on a table), because they also write back through the
  class's CRUD API.
- **Absolute URLs.** They are fetched by each viewer's browser, not by the
  generated backend: the other host sees the viewer's IP address and the page as
  ``Referer``, it must allow the page's origin (CORS), and an ``http://`` URL is
  blocked as mixed content on a page served over ``https``. No credentials are
  sent. Prefer a path on the generated backend, which can call the other service
  itself.
- **In the editor.** The ``data-endpoint`` attribute of a metric card, of a chart
  and of each chart series (the *Endpoint* field of the metric card, of the chart
  and of the series manager).

Map Component
-------------

``Map`` is a ``ViewComponent`` that renders an interactive OpenStreetMap tile layer
with one or more **typed data layers** stacked on top.  It requires no API key.
See :ref:`maps` for full documentation including the column contract table,
auto-detection rules, and the generated-code guide.

**Map constructor parameters**

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Parameter
     - Default
     - Description
   * - ``name``
     - (required)
     - Unique component name.
   * - ``title``
     - ``None``
     - Optional heading displayed above the map.
   * - ``center_latitude``
     - ``0.0``
     - Initial map centre latitude (decimal degrees).
   * - ``center_longitude``
     - ``0.0``
     - Initial map centre longitude (decimal degrees).
   * - ``zoom``
     - ``10``
     - Initial zoom level (1 = world, 18 = street).
   * - ``fit_to_data``
     - ``None``
     - Open the map on the data of its layers instead of the centre and zoom.
       ``None`` does so while centre and zoom have their default values.
   * - ``layers``
     - ``[]``
     - List of ``MapLayer`` instances to render on this map.

``WorldMap`` and ``LocationMap`` are thin subclasses of ``Map`` that forward all
keyword arguments unchanged.

**MapLayerType**

.. code-block:: python

   from besser.BUML.metamodel.gui.dashboard import MapLayerType

   MapLayerType.points     # lat/lng markers
   MapLayerType.geojson    # GeoJSON polygons or lines
   MapLayerType.choropleth # value-coloured GeoJSON + auto legend
   MapLayerType.heatmap    # density heat layer

When ``layer_type`` is ``None``, ``effective_layer_type()`` infers the type from the
configured field references and, as a final fallback, from the bound class's attribute
names and types. See :ref:`maps` for the full auto-detection rules.

**MapLayer constructor parameters**

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Parameter
     - Default
     - Description
   * - ``name``
     - (required)
     - Unique layer name.
   * - ``label``
     - ``None``
     - What the legend calls the layer, in any characters; ``None`` → its ``name``.
   * - ``layer_type``
     - ``None``
     - ``MapLayerType`` value; ``None`` → auto-detect.
   * - ``data_binding``
     - ``None``
     - ``DataBinding`` linking this layer to a domain ``Class``.
   * - ``latitude_field``
     - ``None``
     - ``Property`` for row latitude (``points`` / ``heatmap``).
   * - ``longitude_field``
     - ``None``
     - ``Property`` for row longitude (``points`` / ``heatmap``).
   * - ``label_field``
     - ``None``
     - ``Property`` shown in the popup (all types, optional).
   * - ``weight_field``
     - ``None``
     - ``Property`` used as heat intensity (``heatmap``, optional).
   * - ``geojson_field``
     - ``None``
     - ``Property`` containing a GeoJSON string (``geojson`` / ``choropleth``).
   * - ``value_field``
     - ``None``
     - ``Property`` used to colour regions (``choropleth``).

**Python code example — multi-layer map**

.. literalinclude:: ../../../../examples/documentation/map_model.py
   :language: python

Layout and Styling
------------------

The metamodel provides fine-grained control over how components are arranged and styled:

- **LayoutType**: Defines the arrangement strategy for child components within a container.
  Supported values: ``vertical``, ``horizontal``, ``grid``, ``stack``.
- **Alignment**: Controls how components are aligned within their container
  (e.g., start, center, end, justify).
- **UnitSize**: Specifies the unit of measurement for size values (e.g., pixels, percentages).
- **PositionType**: Determines how a component is positioned (e.g., ``static``, ``relative``,
  ``absolute``, ``fixed``).
- **Style**: A dedicated class for visual customization that allows setting properties such as
  colors, fonts, borders, padding, and margins on any view component. ``Styling.other_css``
  (``dict[str, str]``) holds the CSS properties that have no attribute of their own, such as
  ``{"text-transform": "uppercase"}``.
- **Stylesheet**: ``GUIModel.stylesheet`` (``str``, default ``""``) holds raw CSS shared by the
  whole GUI: class and compound-selector rules, ``:root`` design tokens (CSS custom
  properties), ``@media`` blocks and state rules such as ``:hover``. Components opt in
  through their ``css_classes``. When a GUI diagram is imported from the web editor,
  every rule not tied to a single element id is kept here in its original order, while
  element-id rules still become that component's ``Styling``.

  .. code-block:: python

      gui_model = GUIModel(
          name="Shop", package="", versionCode="1", versionName="1.0",
          modules={module}, description="",
          stylesheet=":root{--ds-primary:#15293d}\n"
                     ".app-btn{background:var(--ds-primary)}\n"
                     "@media (max-width:850px){.app-btn{width:100%}}\n",
      )

Order of the elements on a page
-------------------------------

The elements of a screen, a container or a form are shown in the order of their ``display_order``. Those
without one come after, in the order they were created, so a screen written in Python reads top to bottom
as its code does. Give ``display_order`` to place an element elsewhere than where it was created.

Checking the screens against the domain model
---------------------------------------------

A screen keeps the classes, attributes, association ends and methods it shows as objects, so a rename in
the domain model needs nothing on the screens. An element that is removed from the domain model stays on
the screen that shows it, and so does every element when the screens are used with another copy of the
model. ``GUIModel.validate(domain_model)`` reports each such reference as a warning that names the screen,
the component and the element:

.. code-block:: python

    book.attributes = book.attributes - {title}
    gui_model.validate(domain_model)["warnings"]
    # ["Element outside the domain model: Screen 'Books', Table 'book_list' refers to attribute 'title',
    #   which is not in the domain model 'Library'. The generated screen shows nothing for it or asks the
    #   API for something it does not have. Remove it from the screen, or add the element back to the
    #   domain model."]

The result has the shape of ``DomainModel.validate()`` (``success``, ``errors``, ``warnings``). Generation
still succeeds with such a reference, so it is a warning and ``errors`` is empty. Called without a domain
model, as ``besser validate`` calls every model, it compares nothing and returns no finding.

Python Code Example
-------------------

The following example demonstrates how to create a simple GUI model programmatically:

.. literalinclude:: ../../../../examples/documentation/gui_model.py
   :language: python
