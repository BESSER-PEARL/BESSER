Java Classes Generator
======================

Plain Java classes for the classes, enumerations and associations of a :doc:`class diagram
<../buml_language/model_types/structural>`.

What you get
------------

One file for each class and each enumeration, with a constructor and a getter and setter for each attribute and each
link.

.. code-block:: java
    :caption: output/Book.java

    public class Book {
        private String title;
        private int pages;

        public Book (String title, int pages) {
            this.title = title;
            this.pages = pages;
        }

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.java_classes import JavaGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    JavaGenerator(library_model).generate()

In the editor: **Generate > OOP > Java Classes**. In a terminal: ``besser generate java model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``package_name``: the Java package of the files, such as ``com.example.library``. Default: no ``package`` line. It does not
  change the folder.

What it does not do
-------------------

- **Translate methods.** The body of a method in the model is Python; the Java method throws
  ``UnsupportedOperationException`` until you write it, and a warning names it.
- **Check values.** Value ranges and OCL constraints are not in the code.
- **Store objects or answer requests.** Use :doc:`spring` for a Java backend with a database.

Types and names
---------------

Attributes, method parameters and results are written with these Java types: ``str`` is ``String``, ``int``, ``float``
and ``bool`` are ``int``, ``double`` and ``boolean``, ``date``, ``datetime`` and ``time`` are ``LocalDate``,
``LocalDateTime`` and ``LocalTime``, ``timedelta`` is ``Duration`` and ``any`` is ``Object``. An attribute with several
values is a ``List``: ``tags: str [0..*]`` is ``List<String>``. The constructor of a
subclass takes its own attributes and then those of all its ancestors, which it passes to ``super(...)``. An abstract
class of the model is a Java ``abstract class``. A class with several parents is refused, since a Java class extends one.

A method has the visibility of the model; ``package`` is written as no modifier, which is how Java says it.

An operation with the name and the parameter types of an accessor (``getName()``) is that accessor and is written once.

An attribute or association end named like a Java keyword gets a trailing underscore, and its accessors keep the name of
the model (``new`` is the field ``new_``, read with ``getNew()``). One named ``class`` is refused when its getter would
be the ``getClass()`` every Java object already has. Every other name is written as it is, also that of a parameter of
the model's methods or of an enumeration literal: rename one that is a Java keyword, or the code does not compile. Only
the code for an :ref:`association class <java_association_classes>` can change other names.

.. _java_association_classes:

Association Classes
-------------------

An association class, such as ``Enrollment`` on the association between ``Student`` and ``Course``, has a field for each
of the two objects it links. Both follow the attributes in its constructors, by name:
``new Enrollment(5, maths, ana)`` for the ends ``course`` and ``student``. ``ana.getEnrollments()`` lists the links of a
student and ``ana.getCourse()`` the courses they lead to; both are read-only, so a new ``Enrollment`` is the way to link
two objects and ``unlink()`` the way to separate them. A missing object, or a second link of the same two, throws
``IllegalArgumentException``. The names follow the rules of the :ref:`Python classes <python_association_classes>`.

An end ``from``, or one named like another keyword of Python but not of Java, gets the prefix ``linked_`` in the
association class: ``enrollment.getLinked_from()``. The linked class keeps the name: ``course.getFrom()``. An end
``class`` that is not refused is ``linked_class``.

.. versionchanged:: 9.1.0
   The class was generated without the two objects, and the association as if it had no class.

Trace Links
-----------

The generator records what each ``.java`` file was generated from: after ``generate()``,
``generator.traced_files["Book.java"]`` names the class (or enumeration) the whole file was generated from
(``sources``) and lists in ``regions`` the lines rendered from each element of it that has an ``id`` (as every
element drawn in the web editor does): the class body (``class``, ``enum``), each attribute's field
(``attribute``) and its getter/setter (``accessors``), each association end's field and accessors
(``association_end``, ``association_accessors``) with the association itself (``association``), each method
(``method``) and each enumeration literal (``literal``). Recording them does not change the generated files.
``build_generation_trace`` in ``besser.utilities.generation_trace`` turns them into a :doc:`traceability model
<../buml_language/model_types/traceability>`; the web editor shows them on its *Traceability* page.
