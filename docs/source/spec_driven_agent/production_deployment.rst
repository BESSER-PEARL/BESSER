Production deployment
=====================

A hosted editor runs the Spec-Driven Agent in its own container,
``besser-wme-smartgen``, next to the regular backend. Generation is the only
path that executes LLM-authored code, so the worker gets the compilers, the
shell sandbox and the LLM credentials, and nothing else; the backend keeps
every other secret and has no compilers at all. This page lists what a
production host needs for that split. The reference definitions are in
``docker-compose.prod.yml`` and ``.github/workflows/deploy-wme.yml``.

Images
------

Both images are built from the root ``Dockerfile``, one target each, and
stamped with the commit they were built from (``BESSER_BUILD_SHA``).

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Service
     - Image (``docker build --target``)
     - Contents
   * - ``besser-wme-backend``
     - ``artefacts.list.lu/besser/web_modeling_editor/backend:latest``
       (``backend``)
     - Python 3.12, the root and backend requirements (including ``ruff``) and
       ``besser``. No Node.js, JDK, Rust, Kotlin or bubblewrap.
   * - ``besser-wme-smartgen``
     - ``artefacts.list.lu/besser/web_modeling_editor/smartgen_worker:latest``
       (``smartgen-worker``)
     - Everything in the backend image, plus Node.js 22 with ``tsc``, JDK 21,
       Rust (``cargo``), ``kotlinc``, ``build-essential``, bubblewrap, passt,
       procps (``ps``) and ``chromium-headless-shell`` for the screen check
       (about 300 MB; ``--build-arg SCREEN_CHECK_BROWSER=0`` leaves it out); no
       ``git``.

The screen check's browser is Debian's ``chromium-headless-shell`` package at
whatever version trixie ships when the image is built; it is not pinned, so a
rebuild picks up Debian's security updates, and ``chromium-headless-shell
--version`` in the verification below records which one a deploy carries. It
runs WebGL in software (``--enable-unsafe-swiftshader``): a page that animates a
3D canvas costs the worker CPU for as long as its screen is open (15 seconds at
most).

The ``Dockerfile`` requires BuildKit (the default builder in current Docker
releases; set ``DOCKER_BUILDKIT=1`` on older ones): the proxy certificates are
read through a ``RUN --mount=type=bind`` of ``ca-certs-extra/``, so they never
get an image layer of their own. The directory ships with a ``.gitkeep`` and
must stay in the build context.

Both targets trust a build-time proxy CA only while building: put its
certificates (``*.crt``) in ``ca-certs-extra/`` and pass ``--build-arg
TRUST_EXTRA_CAS=1``. Before the image is finished the CA is removed again, and
the build fails if a known TLS-inspection CA is still in the system trust
store or, on the worker, in the JDK keystore, which is rebuilt from the
cleaned store for that reason.

.. warning::

   The worker must use the ``smartgen_worker`` image. Left on the ``backend``
   image, it starts normally but has no compilers and no bubblewrap: every
   ``run_command`` is refused and Phase 3 cannot compile TypeScript, Rust or
   Kotlin output. Check the host's compose file before a deploy (the
   workflow cannot reach the host to do it).

The worker service
------------------

Add this service to the host's compose file, unchanged apart from the image
registry if yours differs. It is the ``besser-wme-smartgen`` block of
``docker-compose.prod.yml``:

.. literalinclude:: ../../../docker-compose.prod.yml
   :language: yaml
   :start-at: besser-wme-smartgen:
   :end-before: # Agent simulator:

and, at the top level, its volumes and network:

.. code-block:: yaml

   volumes:
     smartgen_workspace:
       driver: local
     smartgen_run_store:
       driver: local

   networks:
     smartgen_network:
       name: smartgen_network
       driver: bridge

The backend mounts the same volume (``smartgen_workspace:/workspace``) with
``BESSER_LLM_RUN_WORKSPACE_ROOT=/workspace/runs``, because push-to-GitHub and
import-from-GitHub need the backend's OAuth session. Push reads the worker's
finished runs from it. Import writes the repo into it as a run, which is where
the worker finds it when a modify run seeds from that repo. A read-only mount
breaks import: the modify run cannot see the repo and rebuilds from scratch.
The backend never runs generation, so it creates no other runs there.

The durable run store (``BESSER_LLM_RUN_STORE_PATH``, the SQLite file every
run's events are appended to) is on the worker's own volume,
``smartgen_run_store:/var/lib/besser-run-store``, not under the run
workspaces; the backend does not mount it. The sandbox masks that directory
from every run, so keep the store in a directory of its own. On the default
``local`` driver both volumes still sit on the host's Docker disk: a separate
volume keeps the store out of the runs' tree, and only a separate filesystem
(for example a ``local`` volume bound to another partition with
``driver_opts``) keeps one run that fills the disk from stopping every run's
events.

.. note::

   Moving the store from ``/workspace/runs/run_store.sqlite3`` (before this
   layout) starts an empty store on the first deploy: the event history of
   earlier runs, and their replay through ``?after=`` / ``Last-Event-ID``, is
   not carried over. Their workspaces and downloads stay on
   ``smartgen_workspace``. To keep the
   history, stop the worker and copy ``run_store.sqlite3`` (with any
   ``-wal`` / ``-shm`` files beside it) from the old volume into the new one
   before starting it.

To count the runs a server has served without reading their content, copy the
store out of the volume and run
``python -m tests.spec_driven_agent.scripts.run_counts COPY`` from a BESSER
checkout. While the worker runs, take the copy with SQLite's backup (for
example ``sqlite3 STORE ".backup COPY"``): copying the file and its ``-wal``
one by one can catch a write between the two. With the worker stopped, copying
the file with its ``-wal`` file is enough. It opens the copy read-only and prints one count per combination of
target generator, class-count bucket, outcome, stop reason, interruption cause
and key tier, each a fixed label: no request, file, message, name or run id.
Runs whose events were already swept count with their status only.

Container limits
----------------

The worker carries ``mem_limit``, ``pids_limit`` and ``cpus``, like the agent
simulator, with defaults read from ``./.env``: ``SMARTGEN_MEMORY_MB`` (16384),
``SMARTGEN_PIDS_LIMIT`` (4096) and ``SMARTGEN_CPU_CORES`` (4). They are sized
for ``BESSER_LLM_MAX_CONCURRENT_RUNS`` (8) runs building at once (npm and Vite,
``javac`` / ``kotlinc``, ``cargo``, the screen check's browser) plus
``BESSER_LLM_SHELL_SESSION_MAX`` (10) shell sessions' running apps. Threads
count against ``pids_limit``, and a JVM build starts dozens. Limits set too low
kill legitimate builds, so raise them together with those two settings, and
keep ``SMARTGEN_CPU_CORES`` at or below the host's core count: Docker refuses
to start a container asking for more CPUs than the host has.

Each sandbox also has a process limit of its own. Before its command starts,
the worker sets ``pid_max`` in the sandbox's PID namespace to 1024: the sandbox
holds at most 1023 processes and threads at once (723 once its pid numbers
have wrapped, because the kernel then skips the first 300), and a fork past
that fails with ``EAGAIN`` in that sandbox only. A fork bomb in one run's shell
therefore leaves the rest of ``pids_limit`` to the other runs and the worker.
``pids_limit`` still bounds all runs together: bombs in four runs at once can
take nearly all of the default 4096. ``/proc/sys`` is read-only inside the sandbox, so a
run cannot raise its own limit.

This needs Linux 6.14 or later, where ``pid_max`` is per PID namespace, and
``nsenter`` and ``unshare`` (util-linux, in the worker image). On an older
kernel the worker logs a warning once and sets no per-sandbox limit, because
the same write would set the host's ``pid_max``; ``pids_limit`` is then the
only bound on processes. A bomb holds the pids until its processes end: a
command's timeout kills that command's process group, and the end of the run's
shell session (the run ends, or the session is idle for
``BESSER_LLM_SHELL_SESSION_IDLE_SECONDS``) kills every process in its sandbox.
``RLIMIT_NPROC`` does not help: the kernel exempts root, and each sandbox's
user is the worker's root.

Every process the agent starts (the shell sessions' sandboxes, the validators'
sandboxes and the other commands it runs) writes the maximum
``oom_score_adj``, 1000, before it executes, and its children inherit it. When
the container reaches ``mem_limit``, the kernel's OOM killer then kills a
run's process rather than the worker that serves every run. Raising the score
needs no privilege; on a host where it cannot be written, the command fails
to start rather than run without it.

The same processes also start under three per-process limits, inherited by
everything they start and set with soft equal to hard, so a run cannot raise
them back:

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Limit
     - Value
     - Why
   * - ``RLIMIT_FSIZE``
     - 1 GiB
     - One file past it is a runaway (a ``dd``, a log loop) filling the volume
       every run shares. The write fails (``EFBIG``, or ``SIGXFSZ`` kills the
       writer).
   * - ``RLIMIT_NOFILE``
     - 8192
     - Enough for npm, Vite and JVM builds; lowered to the worker's own hard
       limit where that is smaller.
   * - ``RLIMIT_CPU``
     - 7200 s
     - CPU time per process, three times the default run cap of 2400 s, so a
       build or a process that lives as long as the run never reaches it. A
       ``BESSER_LLM_MAX_RUNTIME_SECONDS_HARD_CAP`` above it needs a larger
       ``CHILD_MAX_CPU_SECONDS``.

The values are ``CHILD_MAX_*`` in
``besser/spec_driven_agent/execution/process.py``; each is clamped to the
worker's own hard limit. A test fails when a new process start under
``besser/spec_driven_agent`` skips these limits without an allowlisted reason
(``tests/spec_driven_agent/test_spawn_limits.py``).

Environment
-----------

The backend loads the whole ``./.env`` (``env_file``). The worker has no
``env_file``: it receives only the variables listed in its ``environment``
block, whose values compose substitutes from the same ``./.env``.

**Set in ./.env** (read by the worker through substitution): the LLM
credentials ``BESSER_FREE_LLM_BASE_URL`` / ``_TOKEN`` / ``_MODEL`` /
``_ALT_MODELS``, the ``BESSER_FREE_LLM_FALLBACK_*`` and
``BESSER_SPONSORED_LLM_*`` triples, ``BESSER_DEMO_TOKEN``,
``BESSER_PUBLIC_RUN_ID_SECRET``, ``BESSER_PILOT_LLM_MODEL``, ``BESSER_TELEMETRY_ENABLED`` and, optionally, the
budget overrides (``BESSER_LLM_DEFAULT_MAX_COST_USD``,
``BESSER_LLM_DEFAULT_MAX_RUNTIME_SECONDS``,
``BESSER_LLM_MAX_RUNTIME_SECONDS_HARD_CAP``, ``BESSER_LLM_MAX_CONCURRENT_RUNS``).

**Per-client run cap.** The worker passes ``BESSER_TRUSTED_PROXIES`` and
``BESSER_LLM_MAX_CONCURRENT_RUNS_PER_CLIENT`` through from ``./.env``. While
``BESSER_TRUSTED_PROXIES`` is empty, as it ships, the per-client cap is off and
only ``BESSER_LLM_MAX_CONCURRENT_RUNS`` limits runs. To turn it on, set
``BESSER_TRUSTED_PROXIES`` to the address the host proxy's connections arrive
from inside the worker (with the published port ``127.0.0.1:9001``, usually the
Docker bridge gateway). A wrong value either counts every user as one client
(the cap then answers ``429`` to the whole site) or believes a header any
client can forge; check a run start from two machines after setting it.

**CORS.** Both the backend and the worker set
``CORS_ORIGINS=${CORS_ORIGINS:-https://editor.besser-pearl.org}``, so they
grant credentialed cross-origin requests to the editor's public origin only.
Without it they fall back to the code default (``DEFAULT_CORS_ORIGINS``), which
also allows six ``localhost`` / ``127.0.0.1`` development origins. A deployment
served from another URL sets ``CORS_ORIGINS`` (comma-separated) in ``./.env``;
compose substitutes it into both services. Local development and the local
``docker-compose.yml`` keep the code default. A test sends a preflight from
``http://localhost:5173`` to each service's production allow-list and fails if
it is granted (``tests/utilities/web_modeling_editor/backend/test_prod_cors.py``).

**Never put in ./.env**, because the backend would pick them up:

- ``BESSER_LLM_ENABLE_SHELL_TOOLS`` -- shell tools belong to the worker only,
  which holds nothing but the LLM tokens. On the backend they would run
  model-authored commands next to the SMTP, GitHub OAuth and telemetry
  secrets. See :ref:`spec-driven-shell-tools`.
- ``BESSER_LLM_ENABLE_TOOLCHAIN_VALIDATION`` -- the backend image has no
  compilers to run.
- ``BESSER_LLM_RUN_WORKSPACE_ROOT`` and ``BESSER_LLM_RUN_STORE_PATH`` -- each
  service sets its own in its ``environment`` block. The run store belongs to
  the worker alone.
- ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL=true`` -- keep it off on every hosted
  service (SSRF); the worker sets it to ``false`` explicitly.
- ``BESSER_LLM_SHELL_SANDBOX=off`` -- a development opt-out that runs
  model-authored commands unconfined.

Sandbox and network
-------------------

- ``run_command`` wraps every model-authored command in bubblewrap, which
  needs an unprivileged user namespace. The worker carries four
  ``security_opt`` entries and no added capability:

  - ``seccomp=unconfined`` -- Docker's default seccomp profile blocks the
    namespace and mount calls bubblewrap makes.
  - ``apparmor=unconfined`` -- the default AppArmor profile denies ``mount``.
  - ``systempaths=unconfined`` -- Docker masks parts of ``/proc``, and on
    stock kernels such as Amazon Linux's the kernel then refuses the private
    ``/proc`` that bubblewrap mounts for each command.
  - ``no-new-privileges:true`` -- no process in the container can gain
    privileges through a setuid binary.

  Without the first three the worker fails closed and refuses every command,
  as it does on a kernel that forbids unprivileged user namespaces. The
  trade-off is plain: ``systempaths=unconfined`` unmasks ``/proc`` for the
  worker's own root process. Generated code never runs as that process; it
  runs inside bubblewrap's user namespace. Running the worker as a non-root
  user would narrow the exposure further.
- Each shell session has a network namespace of its own, which a ``pasta``
  process (the image's ``passt`` package) connects to the internet with no
  port forwarded either way: concurrent runs can all use the same port, and
  none can reach another's server or the worker's own API on ``127.0.0.1``.
  pasta needs the tun device, hence ``devices: /dev/net/tun`` on the worker.
  ``BESSER_LLM_SHELL_NETWORK`` is ``private`` there, so a worker without the
  device refuses every command rather than share its network; ``auto`` (the
  code default) falls back to the shared namespace with a warning, and
  ``shared`` keeps it. ``init: true`` reaps the processes bubblewrap leaves
  behind as they exit, which the Python server as PID 1 does not.
  ``BESSER_LLM_SHELL_SESSION_IDLE_SECONDS`` and ``BESSER_LLM_SHELL_SESSION_MAX``
  are passed through the same ``environment`` block.
- A run's commands share one long-lived sandbox, its shell session, so a
  server the agent starts in one command is still up for the next. It is torn
  down when the run ends in any way, when its folder is deleted, and when the
  worker exits (the session's control channel is a pipe to the worker
  process). Two settings bound what sessions hold:
  ``BESSER_LLM_SHELL_SESSION_IDLE_SECONDS`` (900) closes a session that has
  had no command for that long, and ``BESSER_LLM_SHELL_SESSION_MAX`` (10)
  caps live sessions per worker; past it a command gets a one-off sandbox as
  before. A session costs a bubblewrap process and a small Python supervisor
  plus whatever the run left running, so size the worker's memory for
  ``BESSER_LLM_SHELL_SESSION_MAX`` running apps rather than for one command
  at a time.
- The validators that execute generated code run in sandboxes of the same
  kind, each fresh and never the run's shell session, with
  the network cut: the import check after each file write, the import smoke
  check, the startup, create and API probes, and the ``tsc``, ``cargo check``
  and ``npm run build`` checks. When the worker cannot start the sandbox they
  are skipped and reported as unverified, never run unconfined. Tool results
  and findings then say only that the shell sandbox is unavailable; look in
  the worker's log for the cause.
- Three steps need the network and get it, but are sandboxed all the same, so
  what an install runs sees read-only ``/usr/local``, no other runs and a
  stripped environment: the Phase 1 install of a scaffolded frontend, an edit
  run's ``pip install -r requirements.txt`` and the ``pip install --dry-run``
  dependency check. They follow ``BESSER_LLM_SHELL_NETWORK`` like a shell
  session: on a private network an sdist's build code (which pip runs) cannot
  reach the worker's API on ``127.0.0.1`` or the worker's own address, and an
  install whose private network does not come up is refused. The frontend
  install is ``npm ci`` when the folder has a lockfile that matches its
  ``package.json``, else ``npm install``, and runs no package scripts (``--ignore-scripts``). pip is not limited to
  wheels: the generated agent's framework pin needs a package published only
  as an sdist. When the sandbox cannot start, the install is skipped with a
  logged reason, and the frontend build check then reports the frontend's
  dependencies as not installed.
- Each run gets its own writable ``$HOME`` beside its workspace
  (``<run dir>.sandbox-home``), where installs and the npm / cargo caches go;
  ``/usr/local`` and ``/root`` are read-only. The telemetry folder and the
  incident log folder (``BESSER_INCIDENT_LOG_DIR``, default
  ``/app/incidents``, which names other runs) are masked from every run.
  Deleting a run removes its sandbox ``$HOME`` along with its workspace; a
  packaged run loses its sandbox ``$HOME`` and what it installed and built once
  it has freed its slot, a resumable one included (see :doc:`configuration`).
- A finished run's download (its ZIP or single file, and a manifest naming the
  run) is kept in ``<run dir>.download``, which the run's shell cannot see, and
  is opened without following links. A manifest inside a workspace or a
  sandbox ``$HOME`` is never read. Runs finished before this layout (a
  ``.besser_download.json`` in the workspace) are not restored after the
  upgrade: their download, push and modify answer as expired.
- ``cargo check`` has no network, so only crates that the run already fetched
  through ``run_command`` resolve. Otherwise the check is reported as
  "dependencies could not be fetched", a skipped check rather than a compile
  failure.
- The worker is only on ``smartgen_network``, not ``besser_network``: it
  cannot reach the backend, the frontend or the modeling agent by name, and
  still has outbound internet for the LLM endpoints.
- It publishes ``127.0.0.1:9001`` only, so the host's reverse proxy must
  route ``/besser_api/spec-driven/`` to it, except
  ``/besser_api/spec-driven/push-to-github``,
  ``/besser_api/spec-driven/import-github-run`` and
  ``/besser_api/spec-driven/import-generated-code``, which stay on the backend
  with the rest of ``/besser_api/``: they need the GitHub session, which only
  the backend holds, and the worker answers them with a 401.
  ``/besser_api/run-principal`` is outside ``/spec-driven/`` so that it stays
  on the backend too: a GitHub user's principal is keyed by
  ``GITHUB_CLIENT_SECRET``, which the worker does not have. The worker only
  compares hashes, so it needs no secret for run ownership; give both
  services the same ``BESSER_RUN_ACCESS_MODE`` (see
  :ref:`spec-driven-run-ownership`).
- Give ``/besser_api/transform-agent-model-json`` (agent personalization) a
  ``proxy_read_timeout`` of about 600 s. It makes one LLM call per selected
  option in sequence, so several options exceed nginx's 60 s default and
  return a 504 while the backend keeps calling the LLM.

Deploying
---------

The *Deploy WME* workflow builds the images for its ``target`` and pushes
them to ``:latest``; it never logs in to the host. The production host (a LIST
VM reachable only over the LIST VPN) runs watchtower, which pulls new
``:latest`` images every 30 minutes and recreates the containers. Each image is
pushed with Buildx as an OCI index, and the workflow stops unless the registry
then serves that digest for ``:latest``: Artifactory serves a tag's existing
index in preference to a plain manifest, so a plain ``docker push`` reports
success and leaves ``:latest`` on the previous image. The frontend is built
with the editor, backend and assistant URLs and the PostHog key baked in;
without them the assistant connects to ``ws://localhost:8765``. The key comes
from the repository variable ``FRONTEND_POSTHOG_KEY``, and the workflow stops
before pushing anything when it is not set. The modeling agent (``target:
agent`` or ``all``) is built from ``main`` of ``BESSER-PEARL/modeling-agent``.

The workflow then waits, up to 45 minutes, until the public URL serves the new
build: ``/besser_api/`` reports the commit just built as ``besser_build``, and
``/`` links the entry bundle of the frontend image just built. The worker, the
agent and the agent simulator have no public build stamp; they are pushed
before the backend, so a watchtower pass that installed the new backend also
saw them. Compose, ``.env``, catalog and reverse-proxy changes are not part of
the workflow: make them on the host over the VPN.

The model catalog (``BESSER_MODEL_CATALOG``) is validated strictly at startup:
an unknown key, a value of the wrong type or a ``base_url`` without a host
stops the backend and the worker (see :doc:`models`). A catalog edited by hand
on the host is not checked by the workflow, so check it against the image you
are about to deploy before you deploy:

.. code-block:: bash

   docker run --rm -e BESSER_MODEL_CATALOG=/catalog.json \
     -v ./model_catalog.json:/catalog.json:ro <backend image> \
     python -c "from besser.llm.catalog import load_model_catalog as l; print(sorted(l().providers))"

It prints the provider ids, or a ``ModelCatalogError`` naming the field.

Verification
------------

Run these on the host, in the directory of its compose file:

.. code-block:: bash

   # Both containers run the commit that was deployed
   docker compose exec -T besser-wme-backend printenv BESSER_BUILD_SHA
   docker compose exec -T besser-wme-smartgen printenv BESSER_BUILD_SHA

   # The worker has its toolchains, and bubblewrap can start
   docker compose exec -T besser-wme-smartgen sh -c \
     'node --version && tsc -v && cargo --version && kotlinc -version && bwrap --version && ruff --version \
      && chromium-headless-shell --version'
   docker compose exec -T besser-wme-smartgen python -c \
     "from besser.spec_driven_agent.execution.sandbox import sandbox_selftest_error as e; print(e() or 'sandbox OK')"
   docker compose exec -T besser-wme-smartgen python -c \
     "from besser.spec_driven_agent.execution.sandbox import shell_network_is_private as p; print('private network' if p() else 'SHARED network')"

   # Shell tools and toolchain validation are on in the worker ...
   curl -s http://127.0.0.1:9001/besser_api/spec-driven/config | python3 -m json.tool | grep -E 'shell_tools_enabled|toolchain_validation_enabled'
   # ... and off in the backend
   docker compose exec -T besser-wme-backend python -c \
     "from besser.utilities.web_modeling_editor.backend.settings import get_settings as g; print(g().llm_enable_shell_tools, g().llm_enable_toolchain_validation)"

   # The API answers through the public URL
   curl -s -o /dev/null -w '%{http_code}\n' https://<editor-host>/besser_api/

Expected: the same commit twice, the tool versions, ``sandbox OK``, ``private network``, both
features ``true`` in the worker, ``False False`` in the backend, and ``200``.

.. _spec-driven-tier-kill-switch:

Switching a tier off, and rotating its token
--------------------------------------------

The keyless tiers (``free``, ``sponsored``) and the shell can be switched off
without a redeploy or a restart, for example while one is being abused. Each
service reads its kill-switch file (``BESSER_LLM_TIER_SWITCH_FILE``, see
:doc:`configuration`) at every run start and resume. In the worker it is
``/var/lib/besser-run-store/besser_tiers_off``, on the run-store volume, so it
survives a watchtower recreate. The backend serves no runs through the editor,
but its port answers too; there the file is in the container's temp directory
and a recreate removes it.

.. code-block:: bash

   # Switch the free tier and the shell off (names: free, sponsored, shell)
   docker compose exec -T besser-wme-smartgen sh -c 'echo "free shell" > /var/lib/besser-run-store/besser_tiers_off'
   docker compose exec -T besser-wme-backend sh -c 'echo "free shell" > /tmp/besser_tiers_off'

   # Switch everything back on
   docker compose exec -T besser-wme-smartgen rm -f /var/lib/besser-run-store/besser_tiers_off
   docker compose exec -T besser-wme-backend rm -f /tmp/besser_tiers_off

From the next request, a run on a switched-off keyless tier answers ``503``
with ``{"code": "tier_disabled", "tier": "free"}`` and ``Retry-After``; a run
already going finishes. ``shell`` starts new runs without the shell tools and
says so in the log and the run record. A file the service cannot read or
parse switches all three tiers off and logs an error; each run start logs
which tiers the file switches off (``Tier switch file ...`` in the worker's
log).

To rotate a keyless tier's token (``BESSER_FREE_LLM_TOKEN``, its ``_FALLBACK``
and ``_SECONDARY`` variants, ``BESSER_SPONSORED_LLM_TOKEN``) or
``BESSER_DEMO_TOKEN``:

1. Switch the tier off as above, so no new run spends the old token.
2. Issue a new token at the provider and revoke the old one there.
3. Replace the value in the host's ``./.env``; never print it or paste it in
   a ticket.
4. ``docker compose up -d besser-wme-smartgen besser-wme-backend``: compose
   substitutes ``./.env`` only when it creates a container, and this removes
   the backend's switch file.
5. Check that the tier works (``/besser_api/spec-driven/config`` lists the free
   models; one short run on the tier), then remove the worker's switch file.

A new ``BESSER_DEMO_TOKEN`` invalidates every demo link handed out with the
old one.
