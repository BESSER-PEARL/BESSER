Python Test Case Generator
==========================

Tests for the classes of the :doc:`python` generator, written with `pytest <https://docs.pytest.org/>`_ and
`Hypothesis <https://hypothesis.readthedocs.io/>`_.

What you get
------------

One file, ``test_hypothesis.py``, with:

- **structural tests**: each class can be created, unless the model makes it abstract, and has its attributes, each
  enumeration its literals;
- **property-based tests**: Hypothesis builds many objects and checks that attributes keep their values and that links
  respect their multiplicity. An object of an association class gets the two objects it links, and an abstract class is
  tested with objects of its subclasses. Only navigable association ends are tested: the others are not in the class;
- **tests of OCL post-conditions**: a method with a post-condition is called with sample arguments, and the condition,
  translated to Python, must hold.

A ``float`` attribute with a ``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) gets values that fit it.

.. code-block:: python
    :caption: output/test_hypothesis.py

    def test_book_constructor_args():
        sig = inspect.signature(Book.__init__)
        params = list(sig.parameters.keys())
        assert "title" in params, "Missing parameter 'title'"
        assert "pages" in params, "Missing parameter 'pages'"

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.python_classes import PythonGenerator
    from besser.generators.testgen import TestCaseGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    PythonGenerator(library_model).generate()       # the classes to test: classes.py
    TestCaseGenerator(library_model).generate()     # the tests, beside them

Then, with ``pip install pytest hypothesis``, run ``python -m pytest`` in the ``output`` folder.

In the editor: **Generate > Testing > Python Test Cases**. In a terminal: ``besser generate test_case model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``module_name``: the module the tests import the classes from. Default: ``classes``.

What it does not do
-------------------

- **Test other languages or an API.** A :doc:`spring` project comes with JUnit tests of its own, and the :doc:`backend`
  generator writes API tests with ``tests=True``.
- **Test what a method should do**, unless the model says it as a post-condition.
- **Test the invariants** of the model: the Python classes do not enforce them.

Trace Links
-----------

The generator records which lines of ``test_hypothesis.py`` come from which model element: after ``generate()``,
``generator.traced_files["test_hypothesis.py"].regions`` lists, for every class, attribute, enumeration (and its
literals), association end (and its association), method and OCL post-condition that has an ``id`` (as every element
drawn in the web editor does), the line ranges rendered from it and the template block that rendered them
(``structural_tests``, ``attribute_tests``, ``enumeration_tests``, ``literal``, ``strategy``, ``strategy_param``,
``property_tests``, ``setter_tests``, ``association_end_tests``, ``association``, ``method_tests``,
``post_condition``). Recording them does not change the generated file. ``build_generation_trace`` in
``besser.utilities.generation_trace`` turns them into a :doc:`traceability model
<../buml_language/model_types/traceability>`; the web editor shows them on its *Traceability* page.
