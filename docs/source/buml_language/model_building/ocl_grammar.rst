Grammar for OCL specification
=============================

We have designed grammar for parsing OCL constraints. The lexer and parser generated using this grammar can parse all the constraints defined in `Royal and Loyal Example project <https://github.com/jcabot/ocl-repository/blob/master/academic/RoyalAndLoyal/RoyalAndLoyal.ocl/>`_.
The corresponding test cases live in ``tests/BUML/notations/ocl/test_parse_ocl.py``.

The grammar for OCL is shown below:

.. literalinclude:: ../../../../besser/BUML/notations/ocl/BOCL.g4
   :language: antlr
   :caption: besser/BUML/notations/ocl/BOCL.g4

A keyword of the grammar can also be the name of an attribute (``self.size``, ``self.date``, see
`BESSER-PEARL/BESSER#198 <https://github.com/BESSER-PEARL/BESSER/issues/198>`_): the rule ``keyword`` lists the
keywords that may follow a dot (``dotKeywordNavigation``), and ``DATE`` is a ``typeRef`` as well, because BUML's
``DateType`` is named ``date``.

An operation or iterator without a keyword of its own (``->count(x)``, ``->one(x | ...)``) is read by
``arrowNamedCall`` and ``arrowNamedIterator``. The visitor holds the list of their names
(``NAMED_OPERATIONS`` and ``NAMED_ITERATORS`` in ``visitor.py``), so adding one needs no change of the grammar.

The value of a ``let`` replaces its name in the tree, so a tool that walks the tree never sees a ``let``.

The lexer and parser are generated with ANTLR 4.13.1. After a change of the grammar, run in
``besser/BUML/notations/ocl``:

.. code-block:: console

   java -jar antlr-4.13.1-complete.jar -Dlanguage=Python3 -visitor -no-listener BOCL.g4
   ruff check --fix --unsafe-fixes BOCLLexer.py BOCLParser.py

The collection operations the grammar accepts after ``->`` include ``size``,
``isEmpty``, ``notEmpty``, ``sum``, ``includes``, ``excludes``, ``union``, ``asSet``,
``intersection``, ``isUnique``, ``symmetricDifference``, ``subSequence`` and
``subOrderedSet``, alongside the ``forAll``/``exists``/``select``/``reject``/
``collect`` iterators. ``allInstances()`` is accepted in both the ``Class::``
and ``Class.`` spellings. ``isUnique`` takes a feature of the elements (``coll->isUnique(code)``) or a
variable and a body (``coll->isUnique(x | x.code)``). :doc:`../model_types/ocl` lists all a rule can use.

To Evaluate the OCL Constraints you can create the test case using the following code.
It uses the B-OCL interpreter, installed with ``pip install "besser[ocl]"``:

.. note::

  ``constraint.expression`` holds the constraint as a source-text string (always a ``str``),
  while ``constraint.ast`` (on :class:`OCLConstraint`) exposes the parsed AST as an
  :class:`OCLExpression` for downstream tooling that needs to walk the tree.

.. code-block:: python

    from models.library_object import library_model,object_model
    from bocl.OCLWrapper import OCLWrapper


    def test_1():
        wrapper = OCLWrapper(library_model, object_model)
        constraint=list(library_model.constraints)[0]
        print("Query: " + constraint.expression, end=": ")
        res = None
        try:
            res = wrapper.evaluate(constraint)
        except Exception as error:
                print('\x1b[0;30;41m' + 'Exception Occured! Info:' + str(error) + '\x1b[0m')
                res = None
        assert(res==True)
