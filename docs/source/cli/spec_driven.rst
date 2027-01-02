Build an app from a specification
=================================

``besser spec-driven run`` runs the Spec-Driven Agent on your computer: BESSER's generators write what the
model says, a language model writes the rest of the specification, and the result is checked and repaired.

.. warning::

    This command and :doc:`convert --from image <image_import>` are the only ones that call a language model.
    It costs money, and it sends the model and the specification to the provider, and with ``--modify`` or
    ``--force`` what the agent reads of the files in the output folder.

.. code-block:: console

    $ pip install "besser[agents]"
    $ export ANTHROPIC_API_KEY=...
    $ besser spec-driven run --model model.py --spec "A REST API with a statistics page" -o app
    $ besser spec-driven run --model model.py --spec @spec.md -o app --max-cost 1

The API key
-----------

The key is read from the environment only: from the provider's variable when it is set, else from
``BESSER_API_KEY``, which goes to whichever provider the command calls. There is no option for it, because a
command line stays in the shell history. The command names the variable it used and never prints the key.

==============  ========================================================================
``--provider``  Variable
==============  ========================================================================
``anthropic``   ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_AUTH_TOKEN`` (the default provider)
``openai``      ``OPENAI_API_KEY``
``mistral``     ``MISTRAL_API_KEY``
``nebius``      ``NEBIUS_API_KEY``
``local``       none needed
==============  ========================================================================

``--llm`` chooses the language model. ``--base-url`` (or ``ANTHROPIC_BASE_URL``, ``OPENAI_BASE_URL``,
``MISTRAL_BASE_URL``) sends the calls, and the key, to another endpoint.

``BESSER_LLM_EFFORT`` (``low``, ``medium``, ``high``, ``xhigh`` or ``max``) sets how much effort the model puts
into the run (see :doc:`/spec_driven_agent/configuration`).

A second model for the simple steps
-----------------------------------

``--simple-llm`` names a second, cheaper model for the simple steps of the run, such as listing the work and checking
the requirements; ``--llm`` still writes and repairs the code (:ref:`which step goes where <spec-driven-two-models>`):

.. code-block:: console

    $ besser spec-driven run --model model.py --spec @spec.md -o app --simple-provider mistral --simple-llm mistral-small-latest

``--simple-provider`` is needed only when it is another provider's, and ``--simple-base-url`` when it is at another
endpoint. Its key comes from its provider's variable. ``BESSER_API_KEY`` goes to one provider only: when the first
model uses it, a second model of another provider needs its own variable. Both models count against ``--max-cost``.

.. important::
   With a Claude, OpenAI or Mistral model as ``--llm``, ``--simple-llm`` usually makes the run cost more, not less.
   Without it, the provider's own cheap model already does the simple steps and several others, which ``--llm`` then
   does itself. It saves money only when ``--llm`` has no such cheap model and costs more than the second one, as a
   large Nebius model does. See :ref:`the comparison <spec-driven-two-models-cost>`.

A model on your own computer
----------------------------

``--provider local`` talks to an OpenAI-compatible server, by default Ollama at ``http://localhost:11434/v1``.
A vendor's key such as ``OPENAI_API_KEY`` is not sent to it; ``BESSER_API_KEY`` is, when it is set. The command stops
at once when no server listens at an address of this computer or a private network.

.. code-block:: console

    $ besser spec-driven run --model model.py --spec "A REST API" -o app --provider local --llm qwen2.5-coder:7b

On this computer or a private network, an Ollama name such as ``qwen2.5-coder:7b`` or a known open model counts
as free, so only the time cap limits the run. Any other name, and any model at a public address, is counted at a
list price, so that the cost cap works: raise ``--max-cost`` if nobody bills you for it. The first line says which.

The caps
--------

A run stops at $2 (``--max-cost``) and at 30 minutes (``--max-minutes``) unless you choose otherwise. Neither
can be switched off. The cost is an estimate, from the tokens and the model's list price: the provider's
invoice is what counts. The caps are printed before the run starts, unless
``--quiet`` is given:

.. code-block:: text

    spec-driven: local qwen2.5-coder:7b at http://127.0.0.1:61642/v1; at most $2.00 and 30 minutes (this model is counted as free: only the time cap limits the run)
    [0:00 $0.00] generating the base (fastapi_backend)
    [0:08 $0.00] planning the work
    [0:08 $0.00] writing the code
    [0:17 $0.00] checking the app
    Delivered: 14 files written in ok-app, 0.4 minutes, $0.00, 8,856 tokens

(The output of a run against a test server with prepared answers: a real run takes longer.)

The phase lines go to standard error, and only to a terminal. ``--json`` prints one object with ``outcome``,
``files``, ``findings`` by severity, ``not_checked``, ``cost_usd``, ``tokens`` and ``seconds``.

The result
----------

The exit status is 0 only when ``outcome`` is ``delivered``: the work was finished within the caps and no blocker
is left. It is 1 for ``incomplete``, ``stopped`` (Ctrl-C) and ``failed``, with the reasons as errors, and 2 when the
run could not start and nothing was sent. A model with validation errors is not sent either: that is 1, without an
``outcome``. A delivered app can still have warnings, and checks that were not
confirmed: read them.

Ctrl-C stops the run and keeps the files written so far; a second Ctrl-C stops at once. The signal of a caller's time
limit (``SIGTERM``) does the same as the first Ctrl-C. When the provider never answered (a wrong key, an unknown
model), what the generators wrote is removed, so the folder is as it was and the next try needs no ``--force``.

The output folder must be empty, unless ``--force`` is given. ``--modify`` changes, in place, the app that an
earlier run wrote there. Commit the folder first to be able to go back:

.. code-block:: console

    $ besser spec-driven run --model model.py --spec "Add a search page" -o app --modify

What runs on your computer
--------------------------

The agent has no shell, and no option gives it one. To check the app, BESSER starts the generated backend
on this computer. It gets none of your API keys, but on macOS and Windows it runs with your permissions: run
the command where you would run code you did not write. On Linux it runs in a sandbox, or the check is left out.

The command is not offered by ``besser mcp``.
