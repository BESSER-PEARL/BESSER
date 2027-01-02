GUI Text-to-Speech
==================

The GUI *Read text aloud* feature turns the text of a GUI page into speech. A
provider returns WAV audio through the small ``Text2Speech`` contract in
``besser/generators/gui/tts``; it does not start an agent or import the agent's
NLP dependencies. Two providers are implemented, OpenAI and a Piper HTTP
service. To support another engine, add an adapter and extend
``create_text2speech``.

The platform operator picks the provider and model in the backend's environment.
The browser cannot override the provider, service URL, model or voice. A request may bring
its own OpenAI key; using the server's needs a GitHub session and is limited, see
:doc:`../web_editor_backend`.

Where it is used
----------------

- **Preview** -- ``POST /generate-gui-audio`` synthesizes the text blocks of one
  page on demand for the editor's Play buttons. Audio is returned as base64 WAV
  with ``Cache-Control: no-store``; the backend stores nothing. See
  :doc:`../web_editor_backend`.
- **Export** -- the :doc:`react` generator synthesizes the audio of every
  read-aloud text into the generated app's ``public/audio`` while it generates.
  Exported apps play those files with no TTS service or BESSER backend.

Both are explicit actions; nothing is synthesized while typing or personalizing.
Both read only static prose: labels, headings, forms, tables, code, templates and
data-bound text are skipped. The text is read as modeled, after personalization;
no LLM rewrites it in the speech step. Long blocks are split below the provider's
input limit and the WAV chunks are joined into one clip. A page may hold at most
128 text blocks and 80000 characters.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Variable
     - Default
     - Meaning
   * - ``BESSER_GUI_TTS_PROVIDER``
     - ``openai``
     - ``openai`` or ``piper``. Any other value disables GUI TTS (a warning is logged at start-up).
   * - ``BESSER_GUI_TTS_MODEL``
     - ``gpt-4o-mini-tts`` / ``mbarnig/lb_rhasspy_piper_tts``
     - OpenAI: ``gpt-4o-mini-tts``, ``tts-1`` or ``tts-1-hd``. Piper: the deployed model's name.
   * - ``BESSER_GUI_TTS_VOICE``
     - ``coral`` (``gpt-4o-mini-tts``), else ``alloy``
     - OpenAI voice.
   * - ``BESSER_GUI_TTS_SPEED``
     - ``1``
     - 0.25 to 4 for OpenAI. Piper has no speed control and rejects any other value.
   * - ``BESSER_GUI_TTS_URL``
     - ``http://localhost:8000/synthesize``
     - Piper service URL.
   * - ``BESSER_GUI_TTS_SAMPLE_RATE``
     - ``22500``
     - Sample rate of the Piper service's PCM16 output; it must match the service.
   * - ``BESSER_GUI_TTS_LANGUAGE``
     - unset
     - Language of the deployed Piper voice (e.g. ``lb``). Without it, a request that names a language fails, because the voice cannot be matched.
   * - ``OPENAI_API_KEY``
     - unset
     - Key of the OpenAI provider (required for it). The preview and the web app export also accept one per request.

Unset variables that have a default are logged at INFO with the default used. An
invalid or incomplete configuration is logged as a warning, without secrets, and
does not stop unrelated features.

OpenAI
^^^^^^

OpenAI is used when ``BESSER_GUI_TTS_PROVIDER`` is unset or blank. Set the
variables in the environment that launches the backend:

.. code-block:: bash

   export BESSER_GUI_TTS_PROVIDER=openai
   export BESSER_GUI_TTS_MODEL=gpt-4o-mini-tts
   export BESSER_GUI_TTS_VOICE=coral
   export BESSER_GUI_TTS_SPEED=1
   export OPENAI_API_KEY=...

.. code-block:: powershell

   $env:BESSER_GUI_TTS_PROVIDER = "openai"
   $env:BESSER_GUI_TTS_MODEL = "gpt-4o-mini-tts"
   $env:BESSER_GUI_TTS_VOICE = "coral"
   $env:BESSER_GUI_TTS_SPEED = "1"
   $env:OPENAI_API_KEY = "..."

Requests follow the `OpenAI text-to-speech API
<https://developers.openai.com/api/docs/guides/text-to-speech>`_; the SDK is
imported only when audio is generated.

Piper
^^^^^

The adapter supports the PCM16 HTTP service the agent framework's Piper provider
uses. The deployed model must match the declared settings:

.. code-block:: bash

   export BESSER_GUI_TTS_PROVIDER=piper
   export BESSER_GUI_TTS_MODEL=mbarnig/lb_rhasspy_piper_tts
   export BESSER_GUI_TTS_URL=http://localhost:8000/synthesize
   export BESSER_GUI_TTS_SAMPLE_RATE=22500
   export BESSER_GUI_TTS_LANGUAGE=lb

.. code-block:: powershell

   $env:BESSER_GUI_TTS_PROVIDER = "piper"
   $env:BESSER_GUI_TTS_MODEL = "mbarnig/lb_rhasspy_piper_tts"
   $env:BESSER_GUI_TTS_URL = "http://localhost:8000/synthesize"
   $env:BESSER_GUI_TTS_SAMPLE_RATE = "22500"
   $env:BESSER_GUI_TTS_LANGUAGE = "lb"

The service receives ``POST {"text": "..."}`` and returns WAV or mono
little-endian PCM16 bytes (``audio/l16``). The deployed voice fixes the language:
a request for another language fails instead of using the wrong voice. Language
names (``french``) and codes (``fr``) are both accepted.

Designer workflow
-----------------

1. Enable *GUI > Modality > Read text aloud* in the user profile.
2. Apply the profile to the GUI page with the defined GUI personalization rules.
   Enabled text blocks and summaries get Play/Pause and Stop buttons below the
   text; Play requests that block's audio, or asks for another press when the
   browser blocks autoplay.
3. Export the web app. The audio of the final modeled text is generated into
   ``public/audio`` (see :doc:`react`). No preview is needed first.

The canvas controls appear only on personalized variants that have the rule, and
are never saved in the GUI model. The editor holds preview audio as temporary
Blob URLs and releases them when the page, variant or perspective changes or the
text is edited.
