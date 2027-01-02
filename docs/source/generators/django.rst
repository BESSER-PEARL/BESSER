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

The ``README.md`` of the project repeats these steps.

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
Go to the project folder, choose the two secrets and start the containers. Without them, Docker Compose stops and names
the missing variable.

.. code-block:: bash

    export POSTGRES_PASSWORD=...          # the password of the database
    export DJANGO_SECRET_KEY=...          # a long random text; keep it, a new one signs every user out
    export DJANGO_SUPERUSER_PASSWORD=...  # optional: creates the account "admin" with this password

    # Run docker-compose
    docker-compose up

The container creates and applies the migrations when it starts, and stops with Django's message when that fails. It then
serves the project with `gunicorn <https://gunicorn.org/>`_, and the style sheets of the admin with
`WhiteNoise <https://whitenoise.readthedocs.io/>`_.

.. _django_settings_from_environment:

Settings from the environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``settings.py`` reads these variables, with and without containers:

.. list-table::
   :header-rows: 1

   * - Variable
     - Meaning
     - Without it
   * - ``DJANGO_SECRET_KEY``
     - The key that signs the sessions.
     - The key written in ``settings.py``; the compose file asks for one.
   * - ``DJANGO_DEBUG``
     - Debug mode: ``1`` or ``0``.
     - On; off in the container.
   * - ``DJANGO_ALLOWED_HOSTS``
     - The names the server answers to, separated by commas, such as ``club.org,www.club.org``.
     - ``localhost`` only, or no host at all without debug mode; the compose file allows ``localhost`` and ``127.0.0.1``.
   * - ``DJANGO_STATIC_ROOT``
     - The folder for ``manage.py collectstatic``.
     - ``staticfiles`` in the project.

The container serves plain HTTP. Behind a proxy that adds HTTPS, set ``CSRF_TRUSTED_ORIGINS`` in ``settings.py`` as well
(``['https://club.org']``), or Django refuses the sign-in form.

.. versionchanged:: 9.1.0
   The compose file has no passwords of its own, no account is created without ``DJANGO_SUPERUSER_PASSWORD``, and the
   container runs without debug mode. The requirements are Django 5.2, which has long-term support, ``gunicorn`` and
   ``whitenoise``. The PostgreSQL driver is in the requirements only with the container files; without them the project
   uses SQLite.

.. _django_required_columns:

Generating an existing project again
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``generate()`` into a folder that has the project writes the generated files again. Every other file stays: the database
(``db.sqlite3``, or ``data/db`` with containers), the migrations and the files you added. Then run ``makemigrations``
and ``migrate``, or start the containers again.

- Your edits **in generated files** are overwritten, ``settings.py``, ``views.py``, ``tests.py`` and ``README.md``
  included. ``regenerate()`` keeps them, see :doc:`regenerating`.
- ``settings.py`` gets a new ``SECRET_KEY``, which signs every user out, unless ``DJANGO_SECRET_KEY`` is set.
- Files that the model or the options no longer produce stay too, such as the page of a removed class, or
  ``docker-compose.yml`` without ``containerization``. Delete them yourself.
- On a disk that ignores case, as on macOS and Windows, a project or app name that differs from the existing one in upper
  and lower case only is refused. A class can be renamed that way: its pages get the new name.
- A symbolic link in the place of a generated file, or of a folder that holds one, is refused.

.. versionchanged:: 9.1.0
   ``generate()`` deleted the project folder first, with the database and the migrations.

A project that keeps its migrations and its database needs a new migration for every column that is new in
``models.py``. Projects generated with version 9.0.3 or earlier have no columns for ``time``, ``timedelta`` and ``any``
attributes, so these are new too. Django cannot add a column that is required and has no default without a value for the
rows that exist: ``makemigrations`` asks for one, and fails in the container, where nobody can answer. Either

- give the attribute a default value in the model and generate again, or
- run ``makemigrations`` once in a terminal and enter a one-off value. With containers, go around the start script:

.. code-block:: bash

    docker-compose run --rm --entrypoint python web manage.py makemigrations

An attribute with several values (``tags: str [0..*]``) was a field for one value in version 9.0.3 and earlier.
``makemigrations`` and ``migrate`` turn its column into a list, and each value is kept as a list with that value: ``red``
becomes ``["red"]``, and an empty text ``[]``. The code for it is ``_ValueToList`` in ``models.py``.

A containerized project that has a database already keeps the password that database was made with: the PostgreSQL image
reads ``POSTGRES_PASSWORD`` only when it creates the database. Start with the old password in the variable, or change it
in the database first (``ALTER USER postgres PASSWORD '...'``).

A containerized project of version 9.0.3 or earlier needs three more steps:

- Run ``docker-compose up --build`` once: the image built before has neither ``gunicorn`` nor ``whitenoise``.
- Put the ``SECRET_KEY`` of ``settings.py`` in ``DJANGO_SECRET_KEY``, in single quotes because it can contain ``$``, to
  keep the users signed in.
- Change the password of the account ``admin``, which was ``admin``. ``DJANGO_SUPERUSER_PASSWORD`` does not change an
  account that exists: ``docker-compose exec web python manage.py changepassword admin``.

In a project of version 9.0.3 or earlier whose ``DEBUG`` or ``ALLOWED_HOSTS`` line you edited, ``settings.py`` gets a
conflict at the next regeneration, and the project does not start until you resolve it. Take the generated side and put
your values in ``DJANGO_DEBUG`` and ``DJANGO_ALLOWED_HOSTS``. With your side alone, ``DJANGO_SECRET_KEY`` is not read.

.. _django_association_class_migration:

**Models with an association class** need more than that: version 9.0.3 and earlier stored the links without the
association class, and its records without the two objects they belong to. For ``OrderLine`` (with a ``quantity``) between
``Order`` (end ``orders``) and ``Product`` (end ``products``):

- the two foreign keys of ``OrderLine`` are required, so ``makemigrations`` asks for a value for the rows that exist;
- Django cannot turn ``Order.products`` into a field through ``OrderLine``: the migration that ``makemigrations`` writes
  stops with *"you cannot ... add or remove through= on M2M fields"*;
- when an end holds one object, the foreign key that stored the link (``Person.employer``) is **removed with its values**.

Back up the database. With no data to keep, delete it and the migrations and start again. To keep the links, write the
first migration by hand, then run ``makemigrations`` for the rest and ``migrate``. The old records of the association
class cannot be matched to a link, so this one **deletes them, with their attribute values** (each ``quantity``), and
gives each link the values you choose:

.. code-block:: python

    # <app>/migrations/0002_links_in_orderline.py (0001_initial: your last migration)
    import django.db.models.deletion
    from django.db import migrations, models

    def move_links(apps, schema_editor):
        Order, OrderLine = apps.get_model("shop", "Order"), apps.get_model("shop", "OrderLine")
        OrderLine.objects.all().delete()  # these belong to no order and no product
        for order in Order.objects.all():
            for product in order.products.all():
                OrderLine.objects.create(orders=order, products=product, quantity=1)

    def link(to, **options):
        return models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="orderlines", to=to, **options)

    class Migration(migrations.Migration):
        atomic = False  # PostgreSQL does not change a table in the transaction that filled it
        dependencies = [("shop", "0001_initial")]
        operations = [
            migrations.AddField("orderline", "orders", link("shop.order", null=True)),
            migrations.AddField("orderline", "products", link("shop.product", null=True)),
            migrations.RunPython(move_links),
            migrations.RemoveField("order", "products"),
            migrations.AlterField("orderline", "orders", link("shop.order")),
            migrations.AlterField("orderline", "products", link("shop.product")),
        ]

For an end that holds one object the loop is ``for person in Person.objects.exclude(employer=None)``, with
``employer=person.employer``, and ``RemoveField`` takes ``person.employer`` away.

Access the Web Application
--------------------------

**Admin panel**

To access the admin panel of your web app, open your browser and navigate to:

`http://localhost:8000/admin <http://localhost:8000/admin>`_

Login Credentials:
    + *If containerized*: The username is ``admin`` and the password the value of ``DJANGO_SUPERUSER_PASSWORD``. Without that
      variable, create an account with ``docker-compose exec web python manage.py createsuperuser``.
    + *If not containerized*: Use the username and password you set in :ref:`Step A <no_containerization>` (``Create a superuser account``).

The list of a class shows its own and inherited attributes, 50 records on a page. It searches the text attributes and
filters by enumerations, booleans and dates. A link to one object is a field that searches the other class. The records of
an association class are edited inside the two objects they link. A class that is abstract in the model has a table but
no list of its own: a person is created as a member or as a coach.

A method that can be called without a value is an action of the list, for accounts that may change its records. It is
called on each selected record, and the message shows what it returned. What it changed on the record is saved, unless
the method wrote that record to the database itself. A selected record that an earlier call deleted is skipped. When
the method fails, or the database refuses the record, nothing of that call is saved.

The identifier of a record that exists cannot be changed, because Django would save a second record: delete the record
and add it again.

A record is shown by its external id. Without one, it is shown by its ``name``, ``title``, ``label`` or ``email``, own or
inherited, else by its first own attribute.

.. versionchanged:: 9.1.0
   Search, filters and inlines are new. Abstract classes are no longer listed.

**Home page**

`http://localhost:8000 <http://localhost:8000>`_ leads to the admin. With a GUI model that has a ``DataList`` with a data
source (``list_sources``) it shows the home page of the generated pages instead. Its pages are open to everybody and leave out a
:ref:`login component <gui-login>`, with a warning. For a home page of your own, add its
path to the list in ``urls.py`` of the project.

.. versionchanged:: 9.1.0
   ``/`` was the welcome page of Django, and the admin did not save what a method changed. The whole of a composition may
   be left out when the model says so; ``makemigrations`` makes its column nullable and needs no value.

Attributes
----------

Each attribute becomes a model field:

- ``str`` is a ``CharField``, ``int`` an ``IntegerField``, ``float`` a ``FloatField``, ``bool`` a ``BooleanField``,
  ``date`` a ``DateField``, ``datetime`` a ``DateTimeField``, ``time`` a ``TimeField``, ``timedelta`` a
  ``DurationField``, ``any`` a ``JSONField``, and an enumeration a ``CharField`` with its literals as choices.
  An attribute whose type is a class has no field: generation stops and asks for an association instead.
- An optional attribute gets ``null=True, blank=True``, so the admin and the forms accept an empty value.
- An attribute whose name Python or Django keeps for itself (``from``, ``check``, ``pk``, ``objects``), or that Django
  forbids (a last underscore, two in a row), gets the suffix ``_field``: ``from`` is the field ``from_field``. Its column
  and its label in the admin are still ``from``; the pages generated from a GUI model show ``From_field``.
  An association end with such a name gets the prefix ``linked_``, and a literal a last underscore (``None_``); the
  value that is stored and shown is still ``None``.
- A default value becomes ``default=...``. A date, a time or a duration is read from its ISO text
  (``2024-01-31``, ``2024-01-31T08:30``, ``08:30``, ``P1DT2H``); a duration may also be a number of seconds or
  ``1 day, 2:00:00``. The default of an attribute with several values is a list.
- An attribute with several values (``tags: str [0..*]``) is a ``JSONField`` that holds a list and checks the type and
  the number of its values. In the admin and the forms it is entered as JSON: ``["new", "red"]``.

Inheritance
-----------

Every class has a table of its own, and a subclass a one-to-one link to the record of its parent (Django's
multi-table inheritance). A person that is a student is ``person.student``. When a member of the parent, or of another
class that extends it, has the name ``student`` already, Django would refuse the model: the link is then written with
``related_name='+'`` and there is no ``person.student``; use ``Student.objects.get(pk=person.pk)``.

A class may extend several others. It cannot inherit two keys of the same name, so parents whose keys would have one get
others: ``floating_id`` instead of ``id``, and ``floating_vehicle_ptr`` for the link to ``Vehicle`` when both parents
extend it. A boat that is ``Floating`` and ``Motorized`` is one vehicle.

.. warning::
   When you add such a class to a project with data, the keys of its parents may be renamed, and ``makemigrations`` and
   ``migrate`` do not carry the existing records over: write that migration yourself.

Methods
-------

A method with code is copied to the model. One without code gets a body when its name and the attributes say what it does
(``get_name``, ``set_name``), else it raises ``NotImplementedError``. Methods that every Django model has, such as
``save()``, ``delete()`` and ``clean()``, are left to Django when they have no code; ``__str__`` returns the attributes.

Association Classes
-------------------

An association class, such as ``Enrollment`` on the association between ``Student`` and ``Course``, has a required
``ForeignKey`` to each of the two classes, named after the ends (``student``, ``course``), and a ``UniqueConstraint`` on
the pair. When the opposite end holds one object, that foreign key is unique by itself. Deleting a student deletes the
enrollments with it.

``ana.enrollments`` lists the links of a student. A many-to-many association keeps its ``ManyToManyField``, now
``through="Enrollment"``: ``ana.course.all()`` reads it, and the forms and the admin edit the ``Enrollment`` instead. An
end that holds one object has no field of its own: read ``person.jobs.first().employer``. The names follow the rules of
the :ref:`Python classes <python_association_classes>`. When the association class has an attribute ``student_id``, which
is also what Django calls the value of a foreign key ``student``, the foreign key is ``linked_student`` and the attribute
keeps its column.

.. versionchanged:: 9.1.0
   The foreign keys are new. A project with a database needs :ref:`a migration <django_association_class_migration>`.

Value Ranges
------------

The value range of an ``int`` or ``float`` attribute (``min_value`` / ``max_value``, see
:ref:`buml-property-value-range`) is checked like an OCL invariant: the generated model's ``clean()`` method
adds a validation error on the attribute when its value falls outside the range, so the admin and the
generated forms refuse it (``full_clean()`` runs ``clean()``; ``save()`` does not call it on its own).
A field that is ``None`` is not compared, by a range or by an invariant on one attribute.

OCL Invariants
--------------

``clean()`` checks the invariants that compare the attributes of one record: with a value
(``self.quantity > 0``), with a pattern (``self.code.matches('[A-Z]+')``), with an enumeration literal
(``self.status <> Status::CLOSED``) or with each other (``self.shipped >= self.placed``, whose error is on the form as a
whole), and with the operations on text, numbers and dates listed in :doc:`pydantic`. ``<Class>.allInstances()->isUnique(<attribute>)`` becomes ``unique=True`` on the field. Any other invariant is
**not** checked: a ``TODO`` comment on its class in ``models.py`` holds the rule and the reason, and the generator logs a
warning.

Maximum Length
--------------

A ``str`` attribute with a ``max_length`` (see :ref:`buml-property-max-length`) becomes
``models.CharField(max_length=n)``. Without one the field keeps ``max_length=255``.

A ``float`` attribute with a ``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) becomes
``_DecimalField(max_digits=p, decimal_places=s)``, a ``DecimalField`` of ``models.py`` whose value in Python is a ``float``,
so methods and rules can compute with it. Without a precision it stays a ``FloatField``. ``makemigrations`` turns the
column of an existing project into the new one. ``migrate`` keeps every value that fits, and stops with the name of the
attribute at one that does not (``19.999`` for two digits after the point), before it changes the column. Of a ``float``,
15 digits count: ``0.1 + 0.2`` is stored as ``0.3``.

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