Django Generator
================

BESSER provides a code generator for `Django web applications <https://www.djangoproject.com/>`_.
It runs Django's ``startproject`` and ``startapp`` commands, so install Django with the extra:
``pip install "besser[django]"``.
Those commands run with a minimal environment (``PATH``, ``HOME``, locale, ``PYTHONPATH`` and similar):
API keys, tokens and other secrets in the calling process's environment are not passed to them.

You can create the application in two ways:

1. :doc:`Django App with Admin Panel </generators/django/django_admin_panel>` — A Django application with database models and CRUD functionality, accessible via Django’s admin panel.

2. :doc:`Django App with Admin Panel & UI Components </generators/django/django_ui_components>` (**deprecated**) — Includes everything from the Admin Panel version, plus predefined user interfaces such as forms and templates.

.. note::

   The :doc:`../web_editor` supports only the generation of Django apps with the Admin Panel. To generate a Django app with UI Components,
   you must use the Python API.

.. seealso::
   For a Django project that goes beyond the template — custom apps, auth,
   containerisation, tests — the
   :doc:`Spec-Driven Agent <../spec_driven_agent/index>` runs this generator
   first and then lets an LLM customise the result to a natural-language
   request.

.. versionchanged:: 8.0.0
   ``DjangoGenerator.generate()`` raises when generation fails, including
   while updating ``settings.py``, instead of printing the error and
   returning. It writes under ``output_dir`` without
   changing the process's working directory, and refuses to replace an
   existing, non-empty directory that is not a generated Django project (one
   without ``manage.py``). A ``default_value`` that cannot be expressed as a
   literal of the attribute's type raises ``InvalidDefaultValueError``, and a
   method without an implementation that cannot be inferred from the class
   raises ``NotImplementedError`` in the generated code. Inferred bodies
   (``__str__``, getters, predicates) take inherited attributes into account.
   See the
   :doc:`release notes </releases/v8/v8.0.0>`.

Check the guidelines below to learn how to generate a Django app depending on your needs:

.. toctree::
  :maxdepth: 1

  django/django_admin_panel
  django/django_ui_components


.. _deploy:

How to Run the Web Application
---------------------------------

After generating the code, you can run the web application locally (either with or without containers) depending on how you configured the generator.
Keep in mind that the ``containerization`` parameter in the code generator determines whether files for container-based deployment are included.

.. _no_containerization:

A. Running without containerization (``containerization = False``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Recommendation**: Use Python 3.12 or higher for optimal performance.

In this case, you will get a Django project configured to deploy with a 
`SQLite database <https://www.sqlite.org/>`_. 
Go to the project folder and run the following commands to deploy the web app.

.. code-block:: bash

    # Install the dependencies
    pip install -r requirements.txt

    # Prepare the database
    python manage.py makemigrations
    python manage.py migrate

    # Create a superuser account
    python manage.py createsuperuser

    # Start the development server
    python manage.py runserver

B. Running with containerization (``containerization = True``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Requirement**: `Docker Compose <https://docs.docker.com/compose/>`_

In this case, you will get a Django project configured to deploy using software containers: 
one for the Django app server and another for the 
`PostgreSQL database <https://www.postgresql.org/>`_.
Go to the project folder and run the following command.

.. code-block:: bash

    # Run docker-compose
    docker-compose up

The container creates and applies the migrations when it starts, and stops with Django's message when that fails.

.. _django_required_columns:

Generating an existing project again
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A project that keeps its migrations and its database needs a new migration for every column that is new in
``models.py``. Projects generated with version 9.0.3 or earlier have no columns for ``time``, ``timedelta`` and ``any``
attributes, so these are new too. Django cannot add a column that is required and has no default without a value for the
rows that exist: ``makemigrations`` asks for one, and fails in the container, where nobody can answer. Either

- give the attribute a default value in the model and generate again, or
- run ``makemigrations`` once in a terminal and enter a one-off value. With containers, go around the start script:

.. code-block:: bash

    docker-compose run --rm --entrypoint python web manage.py makemigrations

Access the Web Application
--------------------------

**Admin panel**

To access the admin panel of your web app, open your browser and navigate to:

`http://localhost:8000/admin <http://localhost:8000/admin>`_

Login Credentials:
    + *If containerized*: The default username and password are both ``admin``.
    + *If not containerized*: Use the username and password you set in :ref:`Step A <no_containerization>` (``Create a superuser account``).

**Home page**

If you have generated the full web app, you can also check the home page and different forms at:

`http://localhost:8000 <http://localhost:8000>`_

Attributes
----------

Each attribute becomes a model field:

- ``str`` is a ``CharField``, ``int`` an ``IntegerField``, ``float`` a ``FloatField``, ``bool`` a ``BooleanField``,
  ``date`` a ``DateField``, ``datetime`` a ``DateTimeField``, ``time`` a ``TimeField``, ``timedelta`` a
  ``DurationField``, ``any`` a ``JSONField``, and an enumeration a ``CharField`` with its literals as choices.
  An attribute whose type is a class has no field: generation stops and asks for an association instead.
- An optional attribute gets ``null=True, blank=True``, so the admin and the forms accept an empty value.
- A default value becomes ``default=...``. A date, a time or a duration is read from its ISO text
  (``2024-01-31``, ``2024-01-31T08:30``, ``08:30``, ``P1DT2H``); a duration may also be a number of seconds or
  ``1 day, 2:00:00``. The default of an attribute with several values is left out, with a warning in the log: the
  field holds one value.

Value Ranges
------------

The value range of an ``int`` or ``float`` attribute (``min_value`` / ``max_value``, see
:ref:`buml-property-value-range`) is checked like an OCL invariant: the generated model's ``clean()`` method
adds a validation error on the attribute when its value falls outside the range, so the admin and the
generated forms refuse it (``full_clean()`` runs ``clean()``; ``save()`` does not call it on its own).
A field that is ``None`` is not compared, by a range or by an invariant on one attribute.

Maximum Length
--------------

A ``str`` attribute with a ``max_length`` (see :ref:`buml-property-max-length`) becomes
``models.CharField(max_length=n)``. Without one the field keeps ``max_length=255``.

Trace Links
-----------

The generator records which lines of the files it renders come from which model element: after ``generate()``,
``generator.traced_files`` maps each such path (relative to the output directory, e.g.
``<project>/<app>/models.py``) to the line ranges rendered from every element that has an ``id`` (as every element
drawn in the web editor does). ``models.py`` has regions for enumerations and their literals, classes, attributes,
methods and the ``ForeignKey`` / ``ManyToManyField`` / ``OneToOneField`` lines of associations; ``forms.py``,
``views.py``, ``urls.py`` and ``admin.py`` have one region per class (and per method action, or association field).
The per-class HTML pages are traced as a whole to the class and the GUI screen listing it, and ``home.html`` to the
main screen. Files written by ``django-admin`` (``manage.py``, ``settings.py``...) stay file-level. Recording
traces does not change the generated files; see :doc:`traceable_generator`.

Example
-------
* :doc:`../examples/dpp`