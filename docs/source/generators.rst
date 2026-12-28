Code Generators
===============

A generator turns a model into code. It fills templates and calls no language model: the same model gives the same
code, and it costs nothing. (:doc:`Agent personalization <generators/agent_personalization>` can ask a language model to
rewrite the messages of an agent.)

:doc:`guides/choose-generator` helps you pick one, and says when to use the :doc:`Spec-Driven Agent
<spec_driven_agent/index>` instead. The :doc:`command line <cli>` runs every generator without a script, and
``besser generators`` prints their options.

*In the editor* is the entry of the **Generate** menu. A generator without one runs from Python or with
``besser generate <id> model.py -o out``.

From a class diagram
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 22 14

   * - Generator
     - What you get
     - In the editor
     - ``besser`` id
   * - :doc:`Web application <generators/full_web_app>`
     - React frontend, FastAPI backend, database. The editor creates the screens, or you design them in a GUI diagram
     - Web > Web Application
     - ``web_app``
   * - :doc:`Backend <generators/backend>`
     - FastAPI backend with a database
     - Web > Full Backend
     - ``backend``
   * - :doc:`Django <generators/django>`
     - Django project with an admin site
     - Web > Django Project
     - ``django``
   * - :doc:`Spring Boot <generators/spring>`
     - Java backend as a Maven project, with JUnit tests
     - Web > Spring Project
     - ``spring``
   * - :doc:`REST API <generators/rest_api>`
     - FastAPI routes that keep the records in memory
     - –
     - ``rest_api``
   * - :doc:`SQL <generators/sql>`
     - ``CREATE TABLE`` statements for six databases
     - Database > SQL DDL
     - ``sql``
   * - :doc:`Supabase <generators/supabase>`
     - A Supabase migration with row level security
     - Database > Supabase
     - ``supabase``
   * - :doc:`SQLAlchemy <generators/alchemy>`
     - Database classes for Python
     - Database > SQLAlchemy DDL
     - ``sqlalchemy``
   * - :doc:`Python <generators/python>`
     - Python classes
     - OOP > Python Classes
     - ``python``
   * - :doc:`Java <generators/java>`
     - Java classes
     - OOP > Java Classes
     - ``java``
   * - :doc:`Python tests <generators/test_case>`
     - pytest and Hypothesis tests for the Python classes
     - Testing > Python Test Cases
     - ``test_case``
   * - :doc:`Pydantic <generators/pydantic>`
     - Classes that validate data, with the OCL rules of the model
     - Schema > Pydantic Models
     - ``pydantic``
   * - :doc:`JSON Schema <generators/json_schema>`
     - JSON Schema, or Smart Data Models
     - Schema > JSON Schema, Schema > Smart Data Models
     - ``jsonschema``
   * - :doc:`Alloy <generators/alloy>`
     - An `Alloy <https://alloytools.org/>`_ specification, to analyse the model and its OCL rules
     - Formal Methods > Alloy Specification
     - ``alloy``
   * - :doc:`RDF <generators/rdf>`
     - An RDF vocabulary in Turtle
     - –
     - ``rdf``

From a class diagram and a GUI model
------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 22 14

   * - Generator
     - What you get
     - In the editor
     - ``besser`` id
   * - :doc:`React <generators/react>`
     - The frontend of the web application alone
     - –
     - ``react``
   * - :doc:`Flutter <generators/flutter>`
     - A mobile app. **Deprecated**
     - –
     - ``flutter``

From other models
-----------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 22 14

   * - Generator
     - What you get
     - In the editor
     - ``besser`` id
   * - :doc:`Agent <generators/baf>`
     - A chatbot for the BESSER Agentic Framework, from an agent diagram
     - BESSER Agent
     - ``agent``
   * - :doc:`Personalized agent <generators/agent_personalization>`
     - The same agent, adapted to a user profile
     - BESSER Agent
     - –
   * - :doc:`JSON objects <generators/json_object>`
     - The objects of an object diagram as JSON
     - Data > JSON Object Export
     - ``jsonobject``
   * - :doc:`BPMN <generators/bpmn>`
     - BPMN 2.0 XML, from a process
     - BPMN 2.0 XML
     - ``bpmn``
   * - :doc:`PyTorch <generators/pytorch>`
     - A PyTorch network, from a neural network diagram
     - PyTorch
     - ``pytorch``
   * - :doc:`TensorFlow <generators/tensorflow>`
     - A TensorFlow network, from a neural network diagram
     - TensorFlow
     - ``tensorflow``
   * - :doc:`Time-series forecaster <generators/forecaster>`
     - A network that forecasts a series, with training and a backtest
     - PyTorch > Time-Series Forecaster
     - ``forecaster``
   * - :doc:`Qiskit <generators/qiskit>`
     - Python code of a quantum circuit
     - Qiskit Code
     - ``qiskit``
   * - :doc:`Docker Compose <generators/docker_compose>`
     - A Compose file, from a deployment diagram
     - Generate Docker Compose
     - ``docker_compose``
   * - :doc:`Terraform <generators/terraform>`
     - Infrastructure for AWS or Google Cloud, from a deployment model
     - –
     - ``terraform``

After generating
----------------

* :doc:`generators/options`: what you can choose for each generator, in the editor, in Python and on the command line.
* :doc:`generators/class_diagram_support`: which concepts of a class diagram each generator supports.
* :doc:`generators/regenerating`: change the model, generate again and keep the edits you made in the code.
* :doc:`generators/maps`: maps in a web application.
* :doc:`generators/gui_tts`: a web application that reads its texts aloud.
* :doc:`generators/build_generator`: write a generator of your own, and :doc:`make its output traceable
  <generators/traceable_generator>`.

.. toctree::
   :hidden:
   :caption: Web

   generators/full_web_app
   generators/maps
   generators/gui_tts
   generators/react
   generators/flutter

.. toctree::
   :hidden:
   :caption: Backends

   generators/backend
   generators/django
   generators/spring
   generators/rest_api

.. toctree::
   :hidden:
   :caption: Databases

   generators/sql
   generators/alchemy
   generators/supabase

.. toctree::
   :hidden:
   :caption: Classes and schemas

   generators/python
   generators/java
   generators/test_case
   generators/pydantic
   generators/json_schema
   generators/json_object
   generators/rdf
   generators/alloy
   generators/class_diagram_support

.. toctree::
   :hidden:
   :caption: Agents and processes

   generators/baf
   generators/agent_personalization
   generators/bpmn

.. toctree::
   :hidden:
   :caption: Machine learning and quantum

   generators/pytorch
   generators/tensorflow
   generators/forecaster
   generators/qiskit

.. toctree::
   :hidden:
   :caption: Deployment

   generators/docker_compose
   generators/terraform

.. toctree::
   :hidden:
   :caption: After generating

   generators/options
   generators/regenerating

.. toctree::
   :hidden:
   :caption: Your own

   generators/build_generator
   generators/traceable_generator
