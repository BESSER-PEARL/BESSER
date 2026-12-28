Django App with Admin Panel
===========================

A `Django <https://www.djangoproject.com/>`_ project for a :doc:`class diagram
<../../buml_language/model_types/structural>`, with an admin site where you add, change, search and delete the records.

.. _basic_app:

What you get
------------

A project folder with ``manage.py``, ``requirements.txt``, a ``README.md`` that says how to start it, and one application:
the models of your classes and their admin pages. With ``containerization=True`` also a ``Dockerfile``, a ``docker-compose.yml`` with PostgreSQL and the script that
starts the container.

.. code-block:: python
    :caption: library_site/library_app/models.py

    class Book(models.Model):
        """
        Represents a book in the system.
        """
        title =  models.CharField(max_length=255)
        pages =  models.IntegerField()

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.django import DjangoGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    DjangoGenerator(library_model, project_name="library_site", app_name="library_app").generate()

This needs Django: ``pip install "besser[django]"``. To start the project, follow :ref:`deploy`.

In the editor: **Generate > Web > Django Project**. In a terminal: ``besser generate django model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``project_name``: the name of the project folder. Required; it cannot be a Python module that exists, such as ``site``.
- ``app_name``: the name of the application in it. Required.
- ``containerization``: write the files for Docker and PostgreSQL. Default: ``False``.
- ``gui_model`` and ``module``: also write pages with forms from a GUI model: :doc:`django_ui_components` (deprecated).
- ``output_dir``: the folder that gets the project folder. Default: the current folder.

What it does not do
-------------------

- **Create pages for your visitors.** The admin site is for the people who manage the data. For an app with its own screens
  see :doc:`../full_web_app`.
- **Offer an API.** See :doc:`../backend`.
- **Check rules on every save.** The admin and the forms check them; ``save()`` in your own code does not, unless you call
  ``full_clean()`` first.

OCL Constraint Validation
--------------------------

The Django generator automatically generates a ``clean()`` method from OCL (Object Constraint
Language) invariant constraints defined in your B-UML model, the same way the
:doc:`../pydantic` generates field validators.

Defining OCL Constraints
^^^^^^^^^^^^^^^^^^^^^^^^^

You can define OCL constraints on your domain model classes:

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, Constraint, DomainModel, IntegerType, Property

    Player = Class(name="Player", attributes={Property(name="age", type=IntegerType)})

    age_constraint = Constraint(
        name="min_age",
        context=Player,
        expression="context Player inv: self.age > 10",
        language="OCL",
    )
    domain_model = DomainModel(name="Club", types={Player}, constraints={age_constraint})

The same OCL comparison operators (``>``, ``<``, ``>=``, ``<=``, ``=``, ``<>``) documented for the
:doc:`../pydantic` are supported here.

Generated Validation
^^^^^^^^^^^^^^^^^^^^^

For each constrained class, the generator adds a ``clean()`` method that checks every OCL
constraint defined on it and raises a Django ``ValidationError`` (keyed by field name) when one
fails:

.. code-block:: python

    from django.core.exceptions import ValidationError

    class Player(models.Model):
        age = models.IntegerField()
        name = models.CharField(max_length=255)

        def clean(self):
            super().clean()
            errors = {}
            if not (self.age > 10):
                errors.setdefault('age', []).append('age must be > 10')
            if errors:
                raise ValidationError(errors)

.. important::

   Unlike the Pydantic validators, Django does **not** call ``clean()`` automatically on
   ``save()``. It runs as part of ``full_clean()``, which Django's ``ModelForm`` and the admin
   panel already call for you — so OCL constraints are enforced automatically when creating or
   editing entities through the admin panel. If you save model instances directly (e.g. in a
   script or a custom view), call ``full_clean()`` yourself before ``save()`` to get the same
   validation.
