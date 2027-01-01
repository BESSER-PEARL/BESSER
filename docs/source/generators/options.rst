Generator Options
=================

What you can choose for each generator. An option has the same name everywhere:

- **Web editor**: the *Generate* dialog shows the options of the generator. What you choose is
  kept with the project.
- **Python**: a keyword argument of the generator class, for example
  ``SQLGenerator(model, sql_dialect="postgresql")``.
- **Command line**: ``--option sql_dialect=postgresql`` for one run, a list with commas:
  ``--option http_methods=GET,POST``. See :doc:`../cli`.
- **besser.toml**: ``options = { http_methods = ["GET", "POST"] }`` of an output. ``besser plan`` then shows the files,
  routes and packages, each with its reason. See :ref:`besser plan <cli-plan>`.
- **HTTP API**: a key of ``config`` in a generation request, see :doc:`../web_editor_backend`.

An option you leave out keeps its default. A value an option does not take is refused with a message
that names the option and what it takes. A generator that is not listed has no options.

``besser init`` turns some options of a new ``backend`` or ``web_app`` on and writes them to ``besser.toml``: ``tests``,
``uniform_responses``, and ``extra_routes``, which leaves out the routes that nobody calls. Without that file the defaults
below apply.

To add an option, give the constructor of the generator an argument and declare it once, as a
``GeneratorOption`` in the generator's entry of ``besser/generators/registry.py``. The editor's dialog,
the HTTP API and the command line then offer and check it. With ``more=True`` the dialog folds it under the settings that
most people choose. Refresh the tables below with
``python docs/write_generator_options.py``.

.. The rest of this page is written by docs/write_generator_options.py from besser/generators/registry.py.

Java classes (``java``)
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``package_name``
     - Java package of the classes, for example org.acme.library.
     - text
     - none

Pydantic models (``pydantic``)
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``backend``
     - Write the classes of an API's request bodies, named <Class>Create, that give links as ids.
     - on, off
     - off
   * - ``nested_creations``
     - An object of a many-to-many link can be given in full, and not only by its id. Needs a many-to-many association in the model.
     - on, off
     - off

Django project (models + views + admin) (``django``)
----------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``project_name``
     - Name of the Django project and of its folder.
     - text
     - ``myproject``
   * - ``app_name``
     - Name of the Django app that holds the models; it must differ from the project name.
     - text
     - ``myapp``
   * - ``containerization``
     - Add the files that run the project in Docker with a PostgreSQL database.
     - on, off
     - off

Spring Boot backend (JPA entities, repositories, services, REST controllers) (``spring``)
-----------------------------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``app_name``
     - Name of the application and of its main class.
     - text
     - ``Application``
   * - ``spring_boot_version``
     - Version of Spring Boot the project is built with.
     - text
     - ``3.4.4``
   * - ``java_version``
     - Java version the project is compiled for.
     - text
     - ``21``
   * - ``package_name``
     - Java package that holds the generated sources, in lowercase.
     - text
     - ``com.example``

FastAPI backend (CRUD + ORM + schemas) (``backend``)
----------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``http_methods``
     - Which operations the API offers: read, create, update, delete.
     - any of ``GET``, ``POST``, ``PUT``, ``DELETE``
     - ``GET``, ``POST``, ``PUT``, ``DELETE``
   * - ``uniform_responses``
     - Creating, updating and listing answer in the same JSON shape as reading one record, for every class; otherwise the shape depends on the links of the class.
     - on, off
     - off
   * - ``list_search``
     - Lists of the API can also be searched by one text in all text attributes (search=) and filtered by the lowest and highest value of a number (price_from=, price_to=).
     - on, off
     - off
   * - ``tests``
     - Also write tests that create, read, update and delete a record of each class (pytest, in tests/).
     - on, off
     - off
   * - ``accounts``
     - Only people with an account see and change the data. Whoever has the setup code that the app shows when it starts makes the first account, the administrator, who adds the others. Everyone signed in sees and changes all records. The API's docs and health check stay public. When it is off, everyone who reaches the app can change its data.
     - on, off
     - off
   * - ``docker``
     - Also write a Dockerfile that builds an image of the API.
     - on, off
     - off
   * - ``extra_routes``
     - Routes besides create, read, update, delete and search: bulk = /x/bulk/, paginated = /x/paginated/, links = /x/{id}/<end>/; none = no such route; auto = every one, as who calls the API is not known.
     - any of ``auto``, ``none``, ``bulk``, ``paginated``, ``links``
     - ``bulk``, ``paginated``, ``links``
   * - ``docs``
     - Write README.md (how to run it) and API.md (its routes); api_contract.json is always written.
     - on, off
     - on
   * - ``launcher``
     - End main_api.py with the lines that start it; without them, uvicorn main_api:app does.
     - on, off
     - on
   * - ``remove_left_out``
     - Generating again keeps the routes and files that the app has and the settings leave out, and a warning lists them. This takes them out.
     - on, off
     - off

full-stack web app (FastAPI + React + Docker) (``web_app``)
-----------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``uniform_responses``
     - Creating, updating and listing answer in the same JSON shape as reading one record, for every class; otherwise the shape depends on the links of the class.
     - on, off
     - off
   * - ``list_search``
     - Lists of the API can also be searched by one text in all text attributes (search=) and filtered by the lowest and highest value of a number (price_from=, price_to=).
     - on, off
     - off
   * - ``tests``
     - Also write tests that create, read, update and delete a record of each class (pytest, in tests/).
     - on, off
     - off
   * - ``accounts``
     - Only people with an account see and change the data. Whoever has the setup code that the app shows when it starts makes the first account, the administrator, who adds the others. Everyone signed in sees and changes all records. The API's docs and health check stay public. When it is off, everyone who reaches the app can change its data.
     - on, off
     - off
   * - ``components``
     - Components to write although no page uses them, for code of your own, such as FormBlock.
     - a list
     - none
   * - ``docker_name``
     - Name of the app's containers and of the volume with its records, instead of the folder's name: apps in folders of the same name then keep their own records. Under a new name the app starts without records.
     - text
     - none
   * - ``http_methods``
     - Which operations the API offers. The pages need those that they use.
     - any of ``GET``, ``POST``, ``PUT``, ``DELETE``
     - ``GET``, ``POST``, ``PUT``, ``DELETE``
   * - ``extra_routes``
     - Routes besides create, read, update, delete and search: bulk = /x/bulk/, paginated = /x/paginated/, links = /x/{id}/<end>/; none = no such route; auto = those that the pages use.
     - any of ``auto``, ``none``, ``bulk``, ``paginated``, ``links``
     - ``bulk``, ``paginated``, ``links``
   * - ``docker``
     - Write docker-compose.yml and the Dockerfiles.
     - on, off
     - on
   * - ``docs``
     - Write README.md (how to run it) and API.md (its routes); api_contract.json is always written.
     - on, off
     - on
   * - ``launcher``
     - Write start.py and end main_api.py with the lines that start it; the Docker files need them.
     - on, off
     - on
   * - ``remove_left_out``
     - Generating again keeps the routes and files that the app has and the settings leave out, and a warning lists them. This takes them out.
     - on, off
     - off

SQLAlchemy ORM models (``sqlalchemy``)
--------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``dbms``
     - Database the tables are written for and the file connects to.
     - ``sqlite``, ``postgresql``, ``mysql``, ``mssql``, ``mariadb``, ``oracle``
     - ``sqlite``
   * - ``ocl_check_constraints``
     - Write the simple OCL constraints of the model as CHECK constraints of the tables. Needs an OCL constraint in the model.
     - on, off
     - off

SQL CREATE TABLE statements (``sql``)
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``sql_dialect``
     - Database the CREATE TABLE statements are written for.
     - ``sqlite``, ``postgresql``, ``mysql``, ``mssql``, ``mariadb``, ``oracle``
     - ``sqlite``
   * - ``ocl_check_constraints``
     - Write the simple OCL constraints of the model as CHECK constraints of the tables. Needs an OCL constraint in the model.
     - on, off
     - on

Supabase schema and client configuration (``supabase``)
-------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``user_root``
     - Class whose records are the people who sign in with Supabase; each person sees only their own rows (default: User). Needs a class for the people who sign in in the model.
     - a class of the model, or empty
     - ``User``

JSON Schema (``jsonschema``)
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``mode``
     - regular writes one JSON Schema of the model, smart_data a Smart Data Models folder for each class.
     - ``regular``, ``smart_data``
     - ``regular``

Qiskit circuit code (``qiskit``)
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``backend_type``
     - Qiskit backend (default: aer_simulator).
     - text
     - ``aer_simulator``
   * - ``shots``
     - Number of shots for the simulation (default: 1024).
     - a number
     - ``1024``
   * - ``provider``
     - Who runs the circuit: IBM (Aer, IBM Quantum; default) or Quobly's Pioneer emulator.
     - ``ibm``, ``quobly``
     - ``ibm``

FastAPI REST endpoints (``rest_api``)
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``http_methods``
     - Which operations the API offers: read, create, replace, change, delete.
     - any of ``GET``, ``POST``, ``PUT``, ``PATCH``, ``DELETE``
     - ``GET``, ``POST``, ``PUT``, ``PATCH``, ``DELETE``

React frontend (``react``)
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``uniform_responses``
     - Creating, updating and listing answer in the same JSON shape as reading one record, for every class; otherwise the shape depends on the links of the class.
     - on, off
     - off
   * - ``components``
     - Components to write although no page uses them, for code of your own, such as FormBlock.
     - a list
     - none

PyTorch neural network (``pytorch``)
------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``generation_type``
     - PyTorch code style (default: subclassing).
     - ``subclassing``, ``sequential``
     - ``subclassing``
   * - ``channel_last``
     - Permute the input and output of conv layers to the TensorFlow convention. Needs a convolution layer in the model.
     - on, off
     - off

TensorFlow neural network (``tensorflow``)
------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``generation_type``
     - TensorFlow code style (default: subclassing).
     - ``subclassing``, ``sequential``
     - ``subclassing``

PyTorch time-series forecaster (``forecaster``)
-----------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 42 23 15

   * - Option
     - What it does
     - Values
     - Default
   * - ``window``
     - Number of past values the network sees.
     - a number
     - ``24``
   * - ``horizon``
     - Number of future values it returns.
     - a number
     - ``12``
   * - ``season``
     - Period of the series (12 for monthly data).
     - a number
     - ``12``
   * - ``difference``
     - Lag of the difference: 0, 1 or the season.
     - a number
     - none
   * - ``log``
     - Forecast the logarithm of a positive series.
     - on, off
     - on
   * - ``calendar``
     - Add the position in the season as inputs.
     - on, off
     - on
   * - ``standardize``
     - Centre and scale on the training data.
     - on, off
     - on
   * - ``seed``
     - Train one network with this seed.
     - a number
     - ``0``
   * - ``seeds``
     - Train one network per seed and average their forecasts.
     - a list
     - none
   * - ``description``
     - Text for the generated module's docstring.
     - text
     - none
   * - ``channel_last``
     - Permute the input and output of conv layers to the TensorFlow convention. Needs a convolution layer in the model.
     - on, off
     - off
