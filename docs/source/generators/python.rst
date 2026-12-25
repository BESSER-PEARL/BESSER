Python Classes Generator
========================

Plain Python classes for the classes, enumerations and associations of a :doc:`class diagram
<../buml_language/model_types/structural>`.

What you get
------------

One file, ``classes.py``, that needs nothing but Python. Each class has a constructor, a property for each attribute, and a
property for each class it is linked to. Both sides of a link are kept in step.

.. code-block:: python
    :caption: output/classes.py

    class Book:

        def __init__(self, title: str, pages: int):
            self.title = title
            self.pages = pages
        ...
        @property
        def title(self) -> str:
            return self.__title

        @title.setter
        def title(self, title: str):
            self.__title = title

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.python_classes import PythonGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    PythonGenerator(library_model).generate()

In the editor: **Generate > OOP > Python Classes**. In a terminal: ``besser generate python model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

What it does not do
-------------------

- **Check values.** Types are hints: ``Book(title=5, pages=-3)`` is accepted, and so is a missing required link. Value ranges
  and OCL constraints are not in the code. Use the :doc:`pydantic` generator for classes that refuse wrong data.
- **Store objects.** Use :doc:`alchemy` for classes with a database, or :doc:`backend` for a whole API.

Names
-----

An attribute or association end named like a Python keyword, or ``self``, gets a trailing underscore: ``from`` is
written ``from_``, also as a parameter of the constructor. When the model has a ``from_`` as well, it is ``from__``;
``class`` beside a ``class_`` is ``class___``, because ``__class__`` belongs to Python.

The parameters of the constructor without a default come first. An optional, a derived and a defaulted attribute can be
left out: ``Book(title="Dune")``. An attribute with several values (``tags: str [0..*]``) is a ``list[str]``, empty when
left out. Creating an object of an abstract class raises ``TypeError``.

.. versionchanged:: 9.1.0
   Every attribute had to be given, a default of the model was ignored, and an attribute with several values took one.

.. _python_association_classes:

Association Classes
-------------------

An association class, such as ``Enrollment`` (with a ``grade``) on the association between ``Student`` and
``Course``, holds the two objects it links under the names of the association's ends. Both are required:

.. code-block:: python

    link = Enrollment(grade=5, student=ana, course=maths)
    ana.enrollments   # frozenset({link})
    ana.course        # frozenset({maths}): the objects linked by ana.enrollments
    link.course = physics
    link.unlink()     # takes the link off both objects

- The links are the only place where the association is stored. ``ana.enrollments`` (the class name in lower case and
  an ``s``) and ``ana.course`` are read from them and cannot be set: create an ``Enrollment`` to link two objects.
- A second ``Enrollment`` of the same student and course raises ``ValueError``, and so does a second link of an object
  whose opposite end holds one object.
- When one object can be at both ends (an association from a class to itself, or between a class and its subclass), the
  list says at which: ``algebra.requirements_as_prerequisite``.
- A name that is taken gets the prefix ``linked_``, and so does a list name that Python, Java or Django reserves: a book
  lists its ``Loan`` objects under ``linked_loans`` when the association has an end ``loans``.
- An end named like a Python keyword, such as ``from``, is ``from_`` here. In Django it is ``linked_from``, and in Java
  too, unless the name is also a Java keyword (``import`` is ``import_``).

.. versionchanged:: 9.1.0
   The class was generated without the two objects, and the association as if it had no class.

Trace Links
-----------

The generator records which lines of ``classes.py`` come from which model element: after ``generate()``,
``generator.traced_files["classes.py"].regions`` lists, for every enumeration, enumeration literal, class,
attribute, association end (and its association) and method that has an ``id`` (as every element drawn in the web
editor does), the line ranges rendered from it and the template block that rendered them (``enumeration``,
``literal``, ``class``, ``attribute``, ``association_end``, ``association``, ``method``). An attribute's or method's
lines lie within its class's. Recording them does not change the generated file. ``build_generation_trace`` in
``besser.utilities.generation_trace`` turns them into a :doc:`traceability model
<../buml_language/model_types/traceability>`; the web editor shows them on its *Traceability* page.

.. versionchanged:: 8.0.0
   A ``default_value`` is coerced to the attribute's type and emitted as a
   literal. A default that cannot be coerced (for example ``"abc"`` for an
   ``int``), an empty default for a non-string type, or an enumeration default
   that names none of its literals raises ``InvalidDefaultValueError`` at
   generation time.

   A method without an implementation gets a body only when one can be
   inferred from the class (getters, setters, boolean predicates,
   ``__str__``); any other such method is generated with a body that raises
   ``NotImplementedError`` instead of silently doing nothing. See the :doc:`release notes </releases/v8/v8.0.0>`.
