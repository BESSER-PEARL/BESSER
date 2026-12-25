PlantUML-compatible grammar for structural models
=================================================

A B-UML model can also be generated from a class model built with `PlantUML <https://plantuml.com/>`_ .
All you need is to provide the textual model (PlantUML) and our T2M transformation will produce the B-UML 
based model.

Let's see an example with the classic library model.
The textual model written in PlantUML is shown below.

.. literalinclude:: ../../code_eg/structural_grammar/library.plantuml
   :language: console
   :linenos:

And the diagram produced by PlantUML is as follows.

.. image:: ../../img/library_plantuml_2.png
  :width: 350
  :alt: Library model
  :align: center

Save the PlantUML textual model in a file, e.g. ``library.plantuml``. (``.txt`` extension is also allowed)

Then, load and process the model using our grammar and apply the transformation to obtain the B-UML based model.

.. code-block:: python

    # Import methods and classes
    from besser.BUML.notations.structuralPlantUML import plantuml_to_buml
    from besser.BUML.metamodel.structural import DomainModel

    # PlantUML to B-UML model
    library_buml: DomainModel = plantuml_to_buml(plantUML_model_path='library.plantuml')

.. note::
    
    The ``plantUML_model_path`` parameter contains the path and name of the ``.plantuml`` model to be transformed

``library_buml`` is the B-UML model containing the domain specification. You can look up the classes, attributes, relationships, 
etc. For example, you can print the class names as follows.

.. code-block:: python

    # Print class names
    for cls in library_buml.get_classes():
        print(cls.name)

You should get output like this:

.. code-block:: console

    Library
    Book
    Author

.. warning::

    Although the PlantUML notation allows the definition of unnamed associations, for the BESSER platform it is necessary that all 
    associations have a unique name. An unnamed one is named after its two classes, with a warning.

What the model cannot hold of the diagram, and a line that cannot be read, is left out with a Python warning
(``UserWarning``) that says the line. A type that is not in the diagram is read as text. A file with no class diagram is a ``PlantUMLError``. To refuse a diagram with a line
that cannot be read, use ``read_plantuml``, as ``besser convert`` does; it returns the model and the list of messages.
:doc:`PlantUML: import and export </cli/plantuml>` lists what is read.

The other way, ``domain_model_to_plantuml`` returns the PlantUML text of a domain model and the list of what PlantUML
has no place for:

.. code-block:: python

    from besser.BUML.notations.structuralPlantUML import domain_model_to_plantuml

    text, left_out = domain_model_to_plantuml(library_buml)

What is imported
----------------

* Classes (``class``, ``abstract class``) and enumerations, in any order, with or without a body. The opening brace
  can be on the next line.
* Attributes, ``visibility name : type = default``. The type is a B-UML primitive (``string``, ``integer`` and
  ``boolean`` are accepted too), an enumeration or a class. A ``{static}`` attribute is imported as an ordinary one,
  because B-UML attributes have no static flag.
* Methods with any number of parameters, and ``{abstract}``.
* Generalizations (``extends``, ``<|--``, ``--|>``), associations and compositions, with their multiplicities.
  An aggregation becomes a plain association. A class that is only mentioned in a relationship is added to the model.
  The word in a label such as ``"0..* orders"`` is the name of that end.

Attributes and methods can share a line, separated by ``;`` or ``,``. Enumeration literals can also be separated by
spaces.

An association end without a name takes the name of its class. When a class already has an end of that name, for example with two
associations between the same classes, the new end also gets the name of the association
(``Airport`` and ``Airport_arrivesAt``).

Everything else, such as stereotypes, notes, packages, interfaces, the body of a method and relationships with an
enumeration, is left out, and a ``UserWarning`` lists each text with its line number. The classes inside a package are
still imported, and an interface is read as an abstract class.

B-UML model source code
-----------------------

When you run this PlantUML to B-UML transformation, you could also generate a ``.py`` file with the python based code of your B-UML model definition. 
This code is reusable, allowing you to make quick updates to your model. For example, you could add more classes, properties, or update the name 
of the ends of an association.

To generate the py file, set the ``buml_file_path`` parameter with your desired file path in the ``plantuml_to_buml`` method.

.. code-block:: python

    # Import methods and classes
    from besser.BUML.notations.structuralPlantUML import plantuml_to_buml
    from besser.BUML.metamodel.structural import DomainModel

    # PlantUML to B-UML model
    library_buml: DomainModel = plantuml_to_buml(plantUML_model_path='library.plantuml', 
                                                 buml_file_path="buml/model.py")


After running this code, the file ``model.py`` with your B-UML model source code will be created in the ``buml`` folder, containing content similar 
to the following example:

.. literalinclude:: ../../code_eg/structural_grammar/buml/buml_model.py
   :language: python
   :linenos: