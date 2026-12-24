Run the editor in one container
===============================

The all-in-one image runs the whole editor on one machine: the web editor, its
backend (code generation, the Spec-Driven Agent) and the modeling assistant,
behind one port. Use it for an on-prem demo, a classroom server or a laptop
without internet access to the public editor.

.. code-block:: bash

   docker run -p 8080:80 -v besser-data:/data ghcr.io/besser-pearl/besser

Open http://localhost:8080. The editor is ready in a few seconds; the assistant
takes a minute or two longer, while it loads its models.

Models and keys
---------------

The image carries no API key and no hosted free model. Each user enters their
own key in the editor (**Use your own API key**). To use a local model server
such as Ollama, pick the **Local (self-hosted)** provider and enter its base URL:
custom base URLs are allowed in this image, unlike on the public servers.

To give everyone the modeling assistant on one server key instead, pass it at
start: ``-e OPENAI_API_KEY=...``. The backend's AI features (GUI and agent
personalization, read-aloud audio) then use that key too, for everyone who can open the
editor: the image sets ``BESSER_SERVER_AI_ALLOW_ANONYMOUS=true``, because nobody signs in
here. Pass ``-e BESSER_SERVER_AI_ALLOW_ANONYMOUS=false`` to keep them off the key. They are
limited to 60 requests per hour and client address. Behind another reverse proxy, every
user has the proxy's address unless ``FORWARDED_ALLOW_IPS`` names it (see
:doc:`web_editor_backend`).

Another host or port
--------------------

The editor needs the address users open it at. Pass it as ``PUBLIC_URL``:

.. code-block:: bash

   docker run -p 80:80 -e PUBLIC_URL=http://besser.my-school.lan ghcr.io/besser-pearl/besser

Behind an HTTPS reverse proxy, use the ``https://`` address; the assistant then
connects over ``wss://``.

What it keeps
-------------

``/data`` holds Spec-Driven runs and sign-in sessions; mount a volume there to
keep them across restarts. Diagrams and projects stay in each user's browser, as
on the public editor.

Limits
------

* Single-tenant: no sign-in or per-user quotas. Do not expose it to the internet.
* Spec-Driven runs skip compiling the generated code and the screen check, and
  have no shell tools: the image leaves out the compilers, the headless browser
  and the sandbox the public worker uses.
* Deploying a generated app with Docker is off: there is no Docker inside the
  container.

Build it yourself
-----------------

From a BESSER checkout with the editor submodule, next to a checkout of
`modeling-agent <https://github.com/BESSER-PEARL/modeling-agent>`_:

.. code-block:: bash

   docker build --target all-in-one \
     --build-context editor=besser/utilities/web_modeling_editor/frontend \
     --build-context modeling-agent=../modeling-agent \
     -t besser .

The ``Publish all-in-one image`` workflow builds the same image for amd64 and
arm64 and pushes it to ``ghcr.io/besser-pearl/besser`` on every release.
