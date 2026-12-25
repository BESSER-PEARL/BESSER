Java Classes Generator
========================

This code generator produces the Java domain model, i.e. the set of Java classes that represent the entities and 
relationships of a :doc:`../buml_language/model_types/structural`.

Let's generate the code for the Java domain model of our :doc:`../examples/library_example` structural model example. 
You should create a ``JavaGenerator`` object, provide the :doc:`../buml_language/model_types/structural`, and use 
the ``generate`` method as follows:

.. code-block:: python

    from besser.generators.java_classes import JavaGenerator

    generator: JavaGenerator = JavaGenerator(model=library_model)
    generator.generate()

The generator writes **one file per type**: a ``<ClassName>.java`` for every class in the model and a ``<EnumName>.java``
for every enumeration, all in the ``<<current_directory>>/output`` folder. By default no ``package`` declaration is emitted;
the classes look as follows.

.. note::
   The three listings below are checked-in fixtures that predate the current
   template: they still carry a ``package tests.structural.library.output.java;``
   line and a leading comment that the generator no longer emits. Read them for
   the class/field/method shape, not for the file header.

.. literalinclude:: ../../../tests/BUML/metamodel/structural/library/output/java/Author.java
   :language: java
   :linenos:

.. literalinclude:: ../../../tests/BUML/metamodel/structural/library/output/java/Book.java
   :language: java
   :linenos:

.. literalinclude:: ../../../tests/BUML/metamodel/structural/library/output/java/Library.java
   :language: java
   :linenos:

Attributes, method parameters and results are written with these Java types: ``str`` is ``String``, ``int``, ``float``
and ``bool`` are ``int``, ``double`` and ``boolean``, ``date``, ``datetime`` and ``time`` are ``LocalDate``,
``LocalDateTime`` and ``LocalTime``, ``timedelta`` is ``Duration`` and ``any`` is ``Object``. The constructor of a
subclass takes its own attributes and then those of all its ancestors, which it passes to ``super(...)``. An abstract
class of the model is a Java ``abstract class``. A class with several parents is refused, since a Java class extends one.

An operation with the name and the parameter types of an accessor (``getName()``) is that accessor and is written once.

An attribute or association end named like a Java keyword gets a trailing underscore, and its accessors keep the name of
the model (``new`` is the field ``new_``, read with ``getNew()``). One named ``class`` is refused when its getter would
be the ``getClass()`` every Java object already has. Every other name is written as it is, also that of a parameter of
the model's methods or of an enumeration literal: rename one that is a Java keyword, or the code does not compile. Only
the code for an :ref:`association class <java_association_classes>` can change other names.

To emit a ``package`` declaration, pass the ``package_name`` parameter. It is independent of ``output_dir``:
the output directory decides *where* the files are written, ``package_name`` decides what the classes declare.

.. code-block:: python

    from besser.generators.java_classes import JavaGenerator

    generator: JavaGenerator = JavaGenerator(
        model=library_model,
        output_dir="my_java_project",
        package_name="com.example.library",
    )
    generator.generate()

Will result in the following line being added to the beginning of every generated class and enum:

.. code-block:: java

    package com.example.library;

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

Parameters
----------

- ``model``: The input B-UML structural model (required).
- ``output_dir``: Output directory (optional, default: ``output/`` in the current directory).
- ``package_name``: Java package declared at the top of every generated file (optional).
  When omitted, no ``package`` line is emitted.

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
