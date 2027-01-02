Flutter Generator (deprecated)
==============================

.. warning::

   This generator is **deprecated** and may be removed in a later version. For an app that also works on a phone, use the
   :doc:`full_web_app` generator.

A `Flutter <https://flutter.dev/>`_ mobile app for a :doc:`class diagram <../buml_language/model_types/structural>` and a
:doc:`GUI model <../buml_language/model_types/gui>`.

What you get
------------

Three files for a Flutter project of your own: ``main.dart`` with the screens, ``sql_helper.dart`` with the database on the
phone, and ``pubspec.yaml`` with the packages.

.. code-block:: dart
    :caption: output/main.dart

    return MaterialApp(
      title: 'LibraryApp',

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.gui import DataBinding, FieldColumn, GUIModel, Module, Screen, Table
    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.flutter import FlutterGenerator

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

    FlutterGenerator(library_model, library_gui, main_page=screen).generate()

:doc:`../examples/mobile_app_example` is a larger example. This generator is not in the editor. In a terminal:
``besser generate flutter model.py -o out``.

Options
-------

- ``model`` and ``gui_model``: the class diagram and the GUI model.
- ``main_page``: the screen the app opens with.
- ``module``: the module whose screens are generated. Default: the first one.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

What it does not do
-------------------

- **Share data between phones.** Each phone has its own database.
- **Sign people in.** It leaves out a :ref:`login component <gui-login>`, with a warning.
- **Show markers or other layers on a map.** The :doc:`react` generator does.

Map Component
-------------

When a :doc:`Map <../buml_language/model_types/gui>` component is present in the GUI model,
the Flutter Generator adds an interactive map widget to the generated application using the
`flutter_map <https://pub.dev/packages/flutter_map>`_ package with
OpenStreetMap tiles (no API key required). ``pubspec.yaml`` lists ``flutter_map`` and ``latlong2`` only for an app with a
map.

**Generated output**

- The map screen renders a ``FlutterMap`` widget with a ``TileLayer`` for OpenStreetMap
  and the mandatory OSM attribution, centred at the configured
  ``center_latitude`` / ``center_longitude`` and ``zoom``.
- The widget is wrapped in a ``SizedBox`` container to fill the available screen area
  responsively.

.. note::
   Data-bound layers (markers, GeoJSON, choropleth, heatmap — see
   :doc:`maps <./maps>`) are currently rendered by the **React** generator only.
   The Flutter generator produces a static tile view; layer rendering is planned
   as a follow-up.

**Dependencies added to** ``pubspec.yaml``

.. list-table::
   :header-rows: 1
   :widths: 35 20 45

   * - Package
     - Version
     - Purpose
   * - ``flutter_map``
     - ``^7.0.2``
     - Core Flutter mapping widget using Leaflet tiles.
   * - ``latlong2``
     - ``^0.9.1``
     - Latitude/longitude data types consumed by ``flutter_map``.

**Example GUI model usage**, with a class ``location_class`` that has the attributes ``latitude_property``,
``longitude_property`` and ``name_property``:

.. code-block:: python

    from besser.BUML.metamodel.gui.dashboard import Map, MapLayer
    from besser.BUML.metamodel.gui import DataBinding

    # Bind a layer to a domain class with geo attributes
    binding = DataBinding(name="location_binding", domain_concept=location_class)
    store_layer = MapLayer(
        name="stores",
        latitude_field=latitude_property,
        longitude_field=longitude_property,
        label_field=name_property,
        data_binding=binding,
    )
    store_map = Map(
        name="StoreMap",
        title="Store Locations",
        center_latitude=48.8566,
        center_longitude=2.3522,
        zoom=12,
        layers=[store_layer],
    )

Trace Links
-----------

After ``generate()``, ``generator.traced_files`` records which lines of the files the generator rendered come from
which model element, for every element that has an ``id`` (as every class and attribute drawn in the web editor
does, and every screen, by its page id). ``sql_helper.dart`` has a region for each class's table-name constant and ``CREATE TABLE`` statement and for
each attribute's column-name constant; ``main.dart`` has a region for the main screen's home widget and one for
each other screen's widgets. ``pubspec.yaml`` is file-level only. Recording traces does not change the generated
files; see :doc:`traceable_generator`.

.. note::

   The GUI elements the web editor's converter builds carry no ``id`` yet (only a ``component_id``), so the
   screen regions appear only for a GUI model whose screens have one.
