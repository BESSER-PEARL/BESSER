A picture of a class diagram as a model
=======================================

``besser convert`` reads a class diagram from a picture (``.png``, ``.jpg``, ``.jpeg``, ``.webp``), such as a
photo of a whiteboard, when it is asked to with ``--from image``:

.. code-block:: console

    $ export OPENAI_API_KEY=...
    $ besser convert board.png --from image -o model.py
    note: gpt-4o read the picture: compare the model with it
    Converted board.png (1 model) to model.py

.. warning::

    The picture is sent to OpenAI, and the call costs money. The key is read from ``OPENAI_API_KEY``, else from
    ``BESSER_API_KEY``; there is no option for it.

Without ``--from image`` a picture is refused, so no call is made by accident:

.. code-block:: console

    $ besser convert board.png -o model.py
    error: board.png is a picture: reading one asks a language model and costs money, so it is done only on the command line, with --from image

The language model answers with PlantUML text, which is read by the same parser as a ``.plantuml`` file. It is
never executed. When the text is not a class diagram BESSER reads, nothing is written, the exit status is 1 and
the answer is printed: correct it by hand and convert it as a ``.plantuml`` file. With ``--json`` the text is in
``plantuml``. The function ``image_to_buml`` and the web editor, which do not show the answer, leave out a line that
cannot be read and keep the rest.

One picture is read at a time, and the model is written as ``.py`` or ``.json``. ``besser mcp`` does not read
pictures. From Python, use :doc:`image_to_buml <../buml_language/model_building/image_to_buml>`.
