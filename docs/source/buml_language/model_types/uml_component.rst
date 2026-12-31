UML Component model
===================

This metamodel describes **UML 2.5 Component diagrams** — the structural view
of a system as a set of components, the interfaces they provide and require,
and the dependencies between them. It is a first-class B-UML model, alongside
the :doc:`structural <structural>`, :doc:`state machine <state_machine>`, and
:doc:`agent <agent>` metamodels.

.. note::

   This is the UML 2.5 Component metamodel. It is unrelated to the
   :doc:`Deployment architecture model <deployment>`, which models
   cloud-infrastructure concepts. The companion UML Deployment notation is
   the :doc:`UML Deployment model <uml_deployment>`.

The metamodel is split into two modules:

* ``besser.BUML.metamodel.uml_component.uml_component`` — the **vanilla
  UML 2.5 base**.
* ``besser.BUML.metamodel.uml_component.agentic`` — an **agentic-swarm
  extension** layered on top.

The package ``__init__`` re-exports both, so
``from besser.BUML.metamodel.uml_component import *`` exposes every name.

Base metamodel
--------------

* ``Component`` — the canonical node of a Component diagram. Carries a
  ``locality`` (see :ref:`uml-component-locality`) and ``realizes`` — a list
  of structural ``Class`` names this component realizes (UML Realization).
* ``Subsystem`` — a ``Component`` that is also a container of child
  components.
* ``Interface`` — a provided / required interface, referenced by interface
  relationships.
* Every element (``Component``, ``Interface``) has ``tags``: tagged values, a name mapped to a string or a list
  of strings (``{"vendor_features": ["AUTO_INCREMENT"]}``). They carry facts a box has no field for, such as the
  entities a part serves; the editor JSON and ``component_model_to_code`` keep them.
* Relationships: ``InterfaceProvided`` and ``InterfaceRequired`` (Component
  to Interface), and ``ComponentDependency`` (a plain dependency between two
  Components).
* ``ComponentModel`` — the root container (components, interfaces,
  relationships). ``ComponentModel.validate()`` returns a
  ``{"success", "errors", "warnings"}`` dictionary.

Agentic extension
-----------------

The agentic extension describes agents, the capabilities they rely on, and
the relationships between agents.

* ``AgenticComponent`` — a ``Component`` that is an *agent*. Carries an
  ``agent_category`` (``AgentCategory``: ``NONE`` / ``SOLUTION`` /
  ``SUPERVISION`` / ``CONSENSUS`` / ``COLLABORATION``) and
  ``process_model_refs`` -- cross-diagram references to the BPMN processes the
  agent participates in.
* ``Skill`` / ``Tool`` — agent capabilities (plain ``Component``
  subclasses).
* ``AgenticEdge`` is a ``ComponentDependency`` with one of five kinds.

  ================  ==============================================================
  Kind              Endpoints
  ================  ==============================================================
  ``KNOWS``         Agent → skill
  ``USES``          Agent → tool or other resource component, including LLM, DB, RAG
  ``SUPERVISES``    Supervision agent → solution agent
  ``SUBMITS``       Solution agent → supervision agent
  ``COLLABORATES``  Two distinct agents with the same effective role
  ================  ==============================================================

* Both ``ComponentModel.validate()`` and ``AgenticComponentModel.validate()``
  check role direction, collaboration constraints and interface ownership
  for any ``AgenticEdge`` in the model.
  Matching roles include ``SOLUTION``/``SOLUTION``,
  ``SUPERVISION``/``SUPERVISION``, and ``NONE``/``NONE``.
  Each unordered pair can have one collaboration across both forms.
  Supervision and submission are independent. Each agent can participate
  in any number of relationships that satisfy the role rules.
* Set ``collaboration_direction=CollaborationDirection.DIRECTED`` on a
  ``COLLABORATES`` edge to match only its stored ``source`` and ``target``
  in ``agentic_edges()``. Set ``CollaborationDirection.RECIPROCAL`` to match
  in either direction. Omitting the direction preserves legacy reciprocal
  behavior.

Capability interfaces
^^^^^^^^^^^^^^^^^^^^^

For ``KNOWS`` and ``USES``, count the distinct interfaces the target component
provides through ``InterfaceProvided``.

* **Zero** — The dependency records the capability alone.
  ``model.resolve_interface_binding(edge)`` returns ``None``.
* **One** — The dependency implies that the source requires that interface.
  The resolver returns the same interface in both positions of the
  ``(required, provided)`` pair. The diagram can retain its shorthand.
* **Several** — Set ``edge.interface_binding = (required, provided)``.
  Both interfaces must belong to the model. The source must have an
  ``InterfaceRequired`` relationship to the first, and the target must have
  an ``InterfaceProvided`` relationship to the second. The same explicit form
  also works for a provider with one interface.

When editing an existing model, call
``model.add_provided_interface(repository, write_api)``. This registers
``write_api`` and connects it to the provider. If the repository previously
provided only ``read_api``, every incoming shorthand dependency keeps its
identity and gains the explicit pair ``(read_api, read_api)``. The operation
reuses or creates the corresponding required relationship for each agent.
Constructors, JSON import and ordinary ``add_relationship()`` calls assemble
the supplied graph. Validation reports ambiguous shorthand in that graph.

.. _uml-component-locality:

Locality
--------

``Locality`` (``LOCAL`` / ``EXTERNAL`` / ``HYBRID``) classifies where a
component — or a deployment node / artifact — is hosted. It is a BESSER
general profile addition (not part of UML 2.5.1) and is shared, with the
same semantics, with the :doc:`UML Deployment model <uml_deployment>`.

Example
-------

.. code-block:: python

    from besser.BUML.metamodel.uml_component import (
        AgentCategory, AgenticComponent, AgenticComponentModel,
        AgenticEdge, AgenticEdgeKind, Skill,
    )

    advisor = AgenticComponent("CodeAdvisor", agent_category=AgentCategory.SOLUTION)
    search = Skill("CodeSearch")
    knows = AgenticEdge(advisor, search, kind=AgenticEdgeKind.KNOWS)

    model = AgenticComponentModel(
        "agentic_swarm", components={advisor, search}, relationships={knows},
    )
    result = model.validate()  # {"success": ..., "errors": [...], "warnings": [...]}

Supported notations
-------------------

* :doc:`Coding in Python using the B-UML library <../model_building/buml_core>`
* The :doc:`Web Modeling Editor <../../web_editor>` (``ComponentDiagram``).
