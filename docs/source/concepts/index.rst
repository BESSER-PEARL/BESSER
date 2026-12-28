Understand BESSER
=================

BESSER keeps a model of your system and generates source code from it. You
can work on the same model through the visual editor, textual imports, or
the Python library.

.. toctree::
   :hidden:

   ../buml_language
   ../spec_driven_agent/index

The workflow
------------

.. code-block:: text

   Draw or describe a system
             |
             v
       Review its model
             |
             v
       Choose generation
         /           \
   Fixed template   AI customisation
         \           /
          v         v
      Inspect and run the code

A **model** describes part of the system. A class model describes data and
relationships; a GUI model describes screens and their data bindings; other
model types describe agents, processes, or neural networks.

A **diagram** is a visual representation of a model. An editor **project**
groups related diagrams and their settings. Exporting a project saves its
models; generating code produces an application or source files.

Two forms of generation
-----------------------

**Generators** apply templates to a model: the same model gives the same code.
**The Spec-Driven Agent** starts from that code and lets a language model
write what no template covers. :doc:`../guides/choose-generator` says when to
use which, and what each costs.

The modeling assistant and the Spec-Driven Agent have different jobs: the
assistant helps you create and edit diagrams; the Spec-Driven Agent generates
and changes application files.

Learn more
----------

* :doc:`../buml_language`
* :doc:`../spec_driven_agent/index`
