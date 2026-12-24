UML v4 wire shape
=================

The editor stores and sends every UML diagram in the **v4** React Flow shape,
``{"version": "4.x", "type": ..., "nodes": [...], "edges": [...]}``, and the
backend reads only this shape (a v3 ``{elements, relationships}`` model is
answered with HTTP 400, see :doc:`../web_editor_backend`).

The complete field reference, per diagram type, is a Markdown document kept
in the repository:
`uml-v4-shape.md
<https://github.com/BESSER-PEARL/BESSER/blob/development/docs/source/migrations/uml-v4-shape.md>`__
(``docs/source/migrations/uml-v4-shape.md``). It describes the project
envelope, the node and edge types and their ``data`` fields for the class,
object, state machine, agent, user profile, neural network, BPMN, component
and deployment diagrams, the mapping from v3, and the conversion guarantees of
the backend.

Model shape in short
--------------------

* A **node** has ``id``, ``type``, ``position``, ``width``, ``height``,
  ``measured``, ``data`` and an optional ``parentId`` (a child is positioned
  relative to its parent).
* An **edge** has ``id``, ``source`` and ``target`` (node ids), ``type``,
  ``sourceHandle``, ``targetHandle`` and ``data`` with ``points``.
* The element data (names, attributes, methods, roles, multiplicities) lives
  on ``node.data`` and ``edge.data``.

Locks
-----

Three optional fields hold editor state and are not part of B-UML:

* ``locked: true`` on a **node**: it cannot be moved, resized, edited or
  deleted, and what it depends on (its container) cannot be removed.
* ``locked: true`` on an **edge**: it cannot be reconnected, edited or
  deleted.
* ``locked: true`` on the **model**: the whole diagram is read-only; it
  accepts selection and measurement only.

An unlocked element carries no ``locked`` key. The backend does not read the
field and the converters do not emit it, so a lock does not survive a trip
through B-UML.
