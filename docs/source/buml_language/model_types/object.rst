Object model
=============

While the structural metamodel centers on classes and their static structures, the object diagram metamodel enables the 
representation of how these classes are instantiated into objects and interact with each other. The *Object* class 
in the metamodel represents the instances of a *Class* from the structural metamodel. Its object attributes are defined using 
the *AttributeLink* class, and associations with other classes are established using the *LinkEnd* class. In BESSER, 
the object diagram metamodel is primarily utilized for conducting validations or tests on the model. For instance, 
validating OCL rules over instances of the B-UML model.

.. image:: ../../img/object_mm.png
  :width: 700
  :alt: Object metamodel
  :align: center

.. note::

  The classes highlighted in green originate from the :doc:`structural metamodel <structural>`.

Supported notations
-------------------

To create an object model, you can use any of these notations:

* :doc:`Coding in Python Using the B-UML python library <../model_building/buml_core>`
* :doc:`Using PlantUML to design your object model <../model_building/plantuml_object>`

Why Object Models?
------------------

Object models serve several important purposes in the BESSER platform:

- **Validate OCL constraints on concrete instances**: By creating specific object instances,
  you can evaluate Object Constraint Language (OCL) rules against real data to verify that
  your constraints behave as expected.
- **Test metamodel behavior with specific data**: Object models let you exercise your
  structural model with concrete values, catching design issues early before code generation.
- **Demonstrate expected system state**: Object diagrams provide concrete examples of how
  classes are instantiated and related at runtime, making them valuable for documentation
  and communication with stakeholders.

Python Code Example
-------------------

The following example shows how to create object instances from a structural model:

.. literalinclude:: ../../../../examples/documentation/object_model.py
   :language: python

For objects linked to each other, see the :doc:`../../examples/object_example`.

Linking objects
---------------

Set an association end to link objects, on either of the two: ``book.author = ana`` is also in ``ana.books``.

.. code-block:: python

    ana.books = {emma, persuasion}   # an object, or a set of objects
    ana.books = {persuasion}         # replaces the set: emma has no author any more
    persuasion.author = jane         # moves the book: it leaves ana.books
    jane.books = None                # or set(): no books
    ana.add_link(emma, "books")      # keeps every other link

The end then has these objects and no others, and a link that goes is taken from both objects. An object whose end holds
one object moves when it is linked to another. ``add_link`` never takes a link away, so it can also build a model that
breaks a multiplicity, which ``validate()`` then reports. Its ``name`` argument names the link. Reading
an end without objects raises ``AttributeError``. ``with removed_links() as removed:`` lists the links that go while its
body runs.

.. versionchanged:: 9.1.0
   The old link stayed on the other object, and ``None`` was refused. ``add_link`` and ``removed_links`` are new.

Validation
----------

``ObjectModel.validate()`` compares the objects with their classes. It reports two objects with
one name, an object of an abstract class, a value for an attribute the class does not have, an
unknown enumeration literal, and links that break the ends or multiplicities of their association.

Supported Notations (additional)
---------------------------------

Object models can be created and manipulated using:

- B-UML Python library (as shown above)
- PlantUML Object notation (see :doc:`../model_building/plantuml_object`)