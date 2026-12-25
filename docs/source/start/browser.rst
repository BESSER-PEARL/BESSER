.. meta::
   :description: From a model to a running web app with BESSER: draw or describe a class diagram, generate the app, start it with one command.

From a model to a running app
=============================

**Goal:** draw two classes, generate a web app from them and use it on your computer. The model and the code need
no installation, no account and no AI key. To run the app you need Python 3.11 or newer and Node.js 22 or newer.

1. Make a model
---------------

.. figure:: ../images/editor/interface-choice.png
   :width: 640
   :alt: Editor welcome screen offering Model it, Describe it and three examples

   The first screen. **Model it** opens an empty canvas, **Describe it** opens the assistant.

There are three ways in. All of them end in the same place, a class diagram you can change by hand.

**Draw it.** Open `editor.besser-pearl.org <https://editor.besser-pearl.org>`_, choose **Model it**, name the project
``My Library`` and click **Create Project**. Then:

#. Drag a **Class** from the palette to the canvas and double-click it. Name it ``Book``, rename its attribute to
   ``title``, and add ``+ pages: int`` in the line under it.
#. Add a second class, ``Author``, with the attribute ``name``.
#. Click ``Author`` and drag from its edge to ``Book``. The line reads ``1`` at ``Author`` and ``0..*`` at ``Book``: a
   book has one author, an author has any number of books. A double-click on the line lets you change that.

.. figure:: ../images/editor/book-properties.png
   :width: 100%
   :alt: Editor canvas showing a Book class and its title and pages attributes

   A double-click on a class opens its name and attributes in the panel on the right.

**Describe it.** Choose **Describe it** and write, for example: *"A library with books and authors. Each book has a title
and a number of pages, and belongs to one author."* The assistant draws the diagram. It uses a language model: the
free one of the hosted editor, or yours with your own key. Check what it drew before you go on.

**Import it.** **File > Import** reads a project file (``.json`` or ``.py``), data files, a GitHub repository, a picture of
a class diagram or a knowledge graph. The picture needs a language model; the others do not. In Python you can also
start from :doc:`PlantUML <../buml_language/model_building/plantuml_structural>` or
:doc:`draw.io <../buml_language/model_building/drawio_structural>`.

2. Check it
-----------

Open **Quality Check > Syntactic check**. The editor says **Diagram is valid**, or lists what to repair and why.

3. Generate the app
-------------------

Open **Generate > Web > Web Application**. The project has no screens yet, so the button reads **Create screens and
generate**: the editor makes an overview and, for each class, a page with a table and a page for one record. You can change
them later in the GUI diagram.

The browser downloads ``web_app.zip``, and the new screens open in the GUI diagram. The file holds a React frontend, a
FastAPI backend with a database, and a ``README.md``. This step uses no language model: the same model gives the same
code, every time and for free.

4. Run it
---------

Unzip the file, open a terminal in its folder and run:

.. code-block:: bash

   python3 start.py

On Windows, double-click ``start.py`` or run ``python start.py``. The first start installs what the app needs, which takes
a few minutes and an internet connection. Then your browser opens the app on ``http://localhost:3000``: an overview, a
page for the books and one for the authors, where you add, change, search and delete records. The API behind it is
documented on ``http://localhost:8000/docs``. Ctrl+C stops both.

5. Change it
------------

The model is still the source. Add an attribute to ``Book`` and generate again: the new code has it in the database and the
API. The pages keep the fields they had until you say otherwise: open the **GUI** diagram, click the magic wand, tick the pages
under **New fields in tables and forms** and choose **Add**. Then generate.

You get a new folder with an empty database. To keep the records of the old one, see *The Database After a Model Change* in
:doc:`../generators/backend`; to keep edits you made in the code, see :doc:`../generators/regenerating`.

For what a model cannot say, such as a payment provider, or for another framework, ask the :doc:`Spec-Driven Agent
<../guides/build-with-ai>`. It starts from the code of step 3 and lets a language model write the rest.
:doc:`../guides/choose-generator` says when to use which, and what each costs.

.. important::

   The project is stored in this browser only. **File > Export Project** saves it as a file that you can open in another
   browser, or after clearing the site data. The generated code is no backup of the model.

Next steps
----------

* `Your first project <https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/tutorials/first-project.html>`_
  shows step 1 with a picture for each action.
* :doc:`../generators/full_web_app`: what is in the app, its options and its limits.
* :doc:`../generators`: the other things a class diagram can become, from SQL to Spring Boot.
* :doc:`first-model`: the same idea in Python, without the editor.
