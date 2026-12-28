RDF Generator
=============

The classes, attributes and links of a :doc:`class diagram <../buml_language/model_types/structural>` as an RDF vocabulary in
`Turtle <https://www.w3.org/TR/turtle/>`_.

What you get
------------

One file, ``vocabulary.ttl``. A class becomes an ``rdfs:Class``; an attribute becomes an ``rdf:Property`` with its domain and
range.

.. code-block:: turtle
    :caption: output/vocabulary.ttl

    # Class definition
    ex:Book rdf:type rdfs:Class ;
              rdfs:label "Book" .

    # Property definition
    ex:title rdf:type rdf:Property ;
            rdfs:domain ex:Book ;
            rdfs:range xsd:string ;
            rdfs:label "title" .

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.rdf import RDFGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    RDFGenerator(library_model).generate()

This generator is not in the editor. In a terminal: ``besser generate rdf model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

What it does not do
-------------------

- **State constraints.** Multiplicities, value ranges, methods and OCL constraints are not in the vocabulary.
- **Name both directions of a link.** An association gives one property, named after one of its two ends.
- **Describe objects.** The file has the classes, no individuals.

Names
-----

An element is written as ``ex:<name>``, or with the URI of its metadata when it has one. A character that Turtle does not
allow there is percent-encoded (``Reader's`` becomes ``ex:Reader%27s``); ``rdfs:label`` keeps the name as it is in the
model.

Trace Links
-----------

The generator records which lines of ``vocabulary.ttl`` come from which model element: after ``generate()``,
``generator.traced_files["vocabulary.ttl"].regions`` lists, for every class, generalization, attribute, association,
enumeration and enumeration literal that has an ``id`` (as every element drawn in the web editor does), the line
ranges rendered from it and the template block that rendered them (``class``, ``generalization``, ``attribute``,
``association``, ``enumeration``, ``literal``). A generalization's lines lie within its subclass's. Recording them
does not change the generated file. ``build_generation_trace`` in ``besser.utilities.generation_trace`` turns them
into a :doc:`traceability model <../buml_language/model_types/traceability>`; the web editor shows them on its
*Traceability* page.
