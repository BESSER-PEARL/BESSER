Structural model example
========================

This example present the Python code of a basic model (designed with the :doc:`../buml_language`) that describes the typical 
domain of libraries, books and authors. The UML diagram is depicted in the following figure.

.. image:: ../img/library_uml_model.png
  :width: 600
  :alt: Library model
  :align: center

The Python code to specify the B-UML model, including its classes, attributes, and relationships, is presented in the following
code. It then runs six code generators on the model. Running this script writes:

* ``output/classes.py`` (``PythonGenerator``);
* ``output/sql_alchemy.py`` (``SQLAlchemyGenerator``);
* ``output/tables_sqlite.sql`` (``SQLGenerator``);
* ``output/rest_api.py``, ``output/pydantic_classes.py`` and ``output/requirements.txt`` (``RESTAPIGenerator``);
* ``output/vocabulary.ttl`` (``RDFGenerator``);
* ``output_backend/``, a complete FastAPI backend (``BackendGenerator``).

.. literalinclude:: ../../../tests/BUML/metamodel/structural/library/library.py
   :language: python
   :linenos:

.. note::
    
    This structural model can also be created :doc:`from a model designed with PlantUML <../buml_language/model_building/plantuml_structural>`, 
    :doc:`from an image <../buml_language/model_building/image_to_buml>`, or even :doc:`from a knowledge graph <../buml_language/model_building/kg_to_buml>`.