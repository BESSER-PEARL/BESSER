See a model: ``besser view`` and ``besser open``
================================================

Draw a model
------------

``besser view`` draws the models of a B-UML ``.py`` file or an editor ``.json`` export. The extension of
``-o`` says as what:

.. code-block:: console

   $ besser view library.py -o library.mmd
   Drew library_model (DomainModel) in library.mmd

``.mmd``
   The text of a `Mermaid <https://mermaid.js.org>`_ diagram, which GitHub, GitLab, VS Code and most
   documentation tools draw. The same model always gives the same text, so the file can be kept under
   version control beside the model.
``.html``
   A page that draws every model of the file. It loads one pinned version of Mermaid from
   ``cdn.jsdelivr.net``, so it needs a network; without one it shows the text of the diagrams.
``.svg``
   An image, drawn by the web editor's render server for a domain, object, state machine, agent or BPMN
   model when one answers at ``WME_NODE_SERVER_URL`` (default ``http://localhost:8080``), and otherwise by
   Mermaid's own command, ``mmdc`` (``npm install -g @mermaid-js/mermaid-cli``).

Without ``-o`` the page is written to a temporary folder and opened in the browser. With ``--json``, in CI
and when standard output is not a terminal, no browser is opened and the path is printed.

A ``.mmd`` or ``.svg`` file holds one diagram; name the model with ``--use`` when the file has several:

.. code-block:: console

   $ besser view objects.py -o objects.mmd --use library_objects
   Drew library_objects (ObjectModel) in objects.mmd

An ``.html`` page takes several names: repeat ``--use``.

Domain and object models are drawn as class diagrams, state machines and agents as state diagrams, and the
BPMN, component, deployment, feature, knowledge graph, neural network and quantum models as flowcharts. A
GUI model has no diagram: use ``besser open``.

Open a model in the web editor
------------------------------

``besser open`` opens a model in the `web editor <https://editor.besser-pearl.org>`_. It uploads nothing.

The editor reads a ``.py`` model by a link when a public GitHub repository holds it. When the file is
committed, unchanged and pushed to one, that link is opened. It names the commit, and the command first
checks that GitHub serves the file and that the editor's importer reads all of it:

.. code-block:: console

   $ besser open tests/BUML/metamodel/structural/library/library.py
   Opened https://editor.besser-pearl.org/?buml=https://github.com/BESSER-PEARL/BESSER/blob/af81622ea29510c942fb4b1d2a8e6b1af7201581/tests/BUML/metamodel/structural/library/library.py

Otherwise the model is written as an editor project beside it (or to ``-o``), for you to import. So is a file
that ``besser convert`` imports, such as a PlantUML ``.puml`` one. A ``.json`` export is imported as it is:

.. code-block:: console

   $ besser open library.py
   note: no link to the file: it has changes that are not committed
   Opened https://editor.besser-pearl.org; import library.editor.json there (in a project, a new one if you have none): File > Import > Project file (.json / .py)

``--editor URL`` opens another editor, such as one that runs on ``http://localhost:8080``.
