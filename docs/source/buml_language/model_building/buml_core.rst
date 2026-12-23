Build a model using the B-UML meta-classes
==========================================

.. note::
    
    This guide shows the definition of a :doc:`../model_types/structural` using the B-UML library in Python. However, any B-UML model can 
    be created using the B-UML libraries. More examples are available :doc:`here <../../examples>`.


The following guide shows how to define the classic Library model (see following image) using the B-UML library in Python.

.. image:: ../../img/library_uml_model.png
  :width: 600
  :alt: Library model
  :align: center

To define your model using B-UML, you must first import the B-UML classes you are going to use. The following classes 
must be imported for this Library modeling example.

.. literalinclude:: ../../../../tests/BUML/metamodel/structural/library/library.py
   :language: python
   :end-before: from besser.generators

Now, we can define the attributes, classes, relationships, and other elements of the model. The following is the definition 
of the *Book* class including its attributes.

.. literalinclude:: ../../../../tests/BUML/metamodel/structural/library/library.py
   :language: python
   :start-at: # Book attributes definition
   :end-at: book: Class

In this example, we are importing and using ``StringType``, ``IntegerType``, and ``DateType`` as primitive data types. But BESSER
also provides additional data types including ``FloatType``, ``BooleanType``, ``TimeType``, ``DateTimeType``, ``TimeDeltaType`` and ``AnyType``.

Different types of relationships can be specified with B-UML such as associations (including binary associations), generalizations, 
generalization sets, and class associations. Using the ``BinaryAssociation`` class, we can specify the relationship between *Library* 
and *Book* as follows. 

.. literalinclude:: ../../../../tests/BUML/metamodel/structural/library/library.py
   :language: python
   :start-at: # Library-Book association definition
   :end-at: lib_book_association:

Finally, create the domain model and add the classes, relationships and other elements of the model.

.. literalinclude:: ../../../../tests/BUML/metamodel/structural/library/library.py
   :language: python
   :start-at: # Domain model definition
   :end-at: associations=


Now, ``library_model`` is your model specified using B-UML. You can access the classes, attributes, relationships, and all the 
elements of the model. For instance, you could print the name attributes of the ``Book`` class as follows.

.. literalinclude:: ../../../../tests/BUML/metamodel/structural/library/library.py
   :language: python
   :start-at: # Getting the attributes
   :end-at: print(

You should get output like this:

.. code-block:: console

    title
    pages
    release

.. note::
    
    You can consult the complete code for this basic example :doc:`here <../../examples/library_example>`.

.. note::
    
    For a detailed description of metamodel elements such as classes, attributes, generalizations and others, 
    please refer to the :doc:`API documentation <../../api>`.





Now that you have a model defined with B-UML, you can use our :doc:`../../generators`, or even build your own for a target technology. 

