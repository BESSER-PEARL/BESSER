Validation and auto-fix
=======================

Phase 3 attempts validation within the run's budget. Core checks need no network
and no Docker. Missing runtime prerequisites do not count as verified execution:

- Python syntax on every ``.py`` file, decoded as Python decodes it (a UTF-8
  BOM or a ``coding:`` line is valid; an undecodable file is a syntax error).
  The file is compiled, not run, so an error Python raises only on import
  (``await`` in a plain function, a late ``from __future__`` import) counts too.
  Installed dependencies and build output (``node_modules``, ``.venv``,
  ``venv``, ``dist``, ``build``) are not the app: no check, ``ruff``
  included, reads or rewrites files there.
- Python declaration contracts: invalid enum members, overwritten declarations,
  and SQLite-incompatible constant CHECK constraints.
- Isolated backend startup and create-request probes. An import or DDL failure
  is a blocker, not a skipped check. Schema changes are checked against router
  consumers as well as syntax.
- Retained ``test_api`` workflows replayed after source changes.

``.ts`` / ``.tsx`` / ``.js`` / ``.jsx`` files get a structural syntax check
(delimiter balance across comments, strings, template literals, regexes and
JSX, plus strict-JSON parsing of the ``attr={{...}}`` containers the generated
table configuration is written as) when they are written, not in the Phase 3
sweep. It needs no Node toolchain. A write reports what it finds to the model,
and an edit that breaks a file that was clean is refused; an edit to a file
that was already broken is never refused, so it can be repaired.

- Dockerfile coherence — referenced ``requirements.txt`` / ``package.json``
  must exist. A ``COPY`` source is resolved against the build context, as
  Docker does: the compose ``build.context`` when a compose file names the
  Dockerfile, else the Dockerfile's own folder. ``COPY --from=<stage>`` copies
  from a build stage and is not checked. This check only reports; it never
  writes a file. A separate repair step before Phase 3 validation restores a
  ``requirements.txt`` that a Phase 2 edit deleted from a FastAPI scaffold;
  ``validate_app``, which writes no source file (a build still writes its
  output folder), does not report a file that step would restore.
  Several other common mistakes are repaired outright without spending
  an LLM turn (``npm ci`` with no lockfile anywhere in the project, or with
  one that does not match its ``package.json``, becomes ``npm install``; a ``COPY`` of a non-existent ``package-lock.json`` is
  dropped).
- Known-incompatible dependencies — a table of pairs that pip resolves
  without complaint but that break at runtime (``passlib`` needs
  ``bcrypt<4.1``: bcrypt 5 rejects the >72-byte secret passlib's self-test
  hashes, so every password hash fails). Each ``requirements.txt`` that
  declares the first package gets the second pinned, unless its declared range
  is already compatible. The same table is applied when scaffold repair writes
  a ``requirements.txt`` and after every agent write to a ``requirements.txt``
  (the write's result lists the change under ``pinned`` and says that packages
  installed from the file before no longer match it), so the delivered file is pinned even when Phase 3 is skipped.
- Local-import resolution — an import naming a module the app does not ship
  where it is used. ``ruff`` is structurally blind to this (a star import
  excuses every name), and it is fatal at startup. Imports the app starts
  without are not checked: inside a ``try`` that handles ``ImportError`` or a
  ``with suppress(ImportError):``, and under ``if TYPE_CHECKING:``. Under a
  catch-all (``except Exception``, ``with suppress(Exception):``) an
  unresolved import is a warning, ``possibly missing module:``, unless it is
  inside a function, the handler goes on to the code after the ``try`` (no
  ``return`` or ``raise`` in it), and the import has a fallback: every
  catch-all handler binds the imported name (another import, ``= None``), or
  each read of it outside the ``try`` body (or its ``else``) or the ``with``
  block comes after another binding of it in the function (a parameter, an
  assignment before the guard or a later one). That is an optional fast path
  the function falls back from. Otherwise the read, after the guard, in the
  handler, in ``finally`` or in a closure, is a ``NameError`` when the import
  failed, so it is reported. A flag set in the handler (``found = False``,
  then ``if found:``) is not followed, so that read is reported too. A package
  declared in the app's manifest satisfies its import name, matched
  case-insensitively and, for names that differ (``python-socketio`` /
  ``socketio``), by name prefix, unless the app ships a module of that name.
  An extra counts as declared too: ``celery[redis]`` declares ``redis``.
- Frontend contract — high-precision correctness defects that leave the UI
  visibly broken: a router with no home route (blank on load), or a form whose
  submit handler is a no-op (cannot save). A form that saves without a REST
  call (browser storage, a hosted database's client, a GraphQL mutation) and an app
  with no server of its own are not reported.
- Data contract — generated code that disagrees with the domain model's
  declared identifier types or server-owned fields, or that fakes success for
  an unimplemented method.
- Framework coherence — generated code importing a rival framework into the
  chosen scaffold (Flask into a FastAPI project).
- Model conformance (modify runs whose class diagram changed, FastAPI backend
  only) — ``sql_alchemy.py`` or a ``<Class>Create`` schema that still defines
  a removed attribute, lacks an added one, declares a changed type as the old
  one, or contradicts a changed optional/required flag, and a renamed class
  still defined only under its old name. Blocker; only the changed attributes
  are checked (a renamed class under its new name), and an app without these
  files reports the check as not run. See :ref:`spec-driven-modify-mode`.
- Generated model-action contracts — actual handler paths and functions, with
  deterministic checks for missing handlers and known unimplemented bodies.
  Absence of a known stub is structural evidence, not proof of business behavior.
- Frontend/backend endpoint coherence — literal ``fetch`` and Axios URLs, and
  the generated client's ``apiRequest(<METHOD>, <path>)`` calls, that match no
  generated backend route, and calls of a typed client function
  (``bookApi.create``, imported from the generated client, also
  through modules that re-export it) it does not have. The typed functions
  are resolved to their routes through the app's ``api_contract.json``. In an
  app that has the generated client, a literal ``fetch`` or Axios call to a
  route the client covers is reported too, naming the client function to call
  instead; a route the client does not cover (one the agent added) is not.
  Such calls are reported once per file and client function, after the calls
  to missing routes and under their own cap, so they never hide one. Warning.
- API call shapes (``api call:``, blocker) — a frontend call with a literal or
  template URL that resolves to exactly one route, checked against that
  route's handler, which is read without importing the app. The calls read are
  ``fetch``, ``axios.<method>`` (with or without a TypeScript type argument),
  the ``axios({method, url, data})`` config form, an ``axios.create()``
  instance defined in the file or imported from the file that defines it, and
  a ``fetch`` wrapper function such as ``api(path, options)``, defined or
  imported by name, the generated client's ``apiRequest`` (its body is the
  ``body`` option) and its typed ``create``/``update`` functions (their body is
  the last argument, cast or not; their responses are already unwrapped and are
  not checked). A wrapper is followed only when it calls
  ``fetch(BASE + path, ...)`` once, passes the caller's options on without a
  method or body of its own, and returns the parsed JSON; an instance or base
  whose URL adds a path (``${API}/v2``, or a constant declared with one) is not
  followed, nor an instance with its own ``transformRequest`` or
  ``transformResponse``.

  * the JSON body: an object literal, written in place or in a variable
    declared with it and otherwise only read, none of whose keys the route
    reads, or one that leaves out a required field. A route with one Pydantic
    model parameter reads the model's fields; otherwise the body has one
    top-level key per body parameter, so a ``/methods/<name>/`` route with
    ``params: dict = Body(embed=True)`` reads ``{"params": {...}}``, never the
    values flat. A key sent beside ``params`` is reported only when the
    handler reads it from inside ``params`` (``params.get('<key>')``); one it
    takes elsewhere, such as an id from the path, is harmless.
  * the response: when every ``return`` of the handler sends a dict literal
    that is not handed to another function, the object's top-level keys. Code
    that uses that object's data only as an array (``Array.isArray``,
    ``.length``, ``.map()``, ``.filter()``, ``Array.isArray(x) ? x : []``, or
    handing it to the setter of a ``useState([])`` whose state is used only as
    an array) or reads only keys it does not have is reported, with the keys
    it has. The generated relation routes answer
    ``{<parent>_id, <end>_count, <end>: [...]}``.

  Generated routes declare ``response_model=None``, so the app's OpenAPI has
  no response schema to compare with; the handler's ``return`` statements are
  what it sends. Only certain cases are reported. Left alone: a body with a
  spread or a computed key, or one held in a variable that is changed
  (``delete body.x`` included); a model with a model-level validator that runs
  before field validation (``root_validator(pre=True)``, ``model_validator``
  in before or wrap mode), which can fill a missing field (a field validator
  cannot); a handler that takes the ``Request`` and can read the raw body
  itself; data passed on or read by one of its real keys; Axios bodies when a
  request interceptor or ``defaults.transformRequest`` is set, and Axios
  responses when a response interceptor or ``defaults.transformResponse`` is;
  and, for ``fetch`` and its
  wrappers, a read of a key the success body lacks (the parsed body is the
  error body too). A ``fetch`` method is the options object's own top-level
  ``method``, wherever it is written. The same finding is attached to the
  write that introduces it.

  A generated ``MethodButton`` is checked against the handler of the method
  it calls as well (``validation/method_parameters.py``, Phase 3 only). The
  button sends a scalar for every parameter: the id of the selected record for
  a parameter typed by a class (a lookup), an enum's value, or a form field's
  value. A handler taking the generated ``params: dict = Body(embed=True)`` is
  reported when, on every call, it refuses one of those keys unless it is a
  dict or list (``if not isinstance(entry, dict): raise ...``) or reads it as a
  mapping (``entry["date"]``, ``entry.get(...)``) with no type test on it
  anywhere in the handler. A use inside a branch, a use after an earlier
  ``return`` or ``raise`` branch that examines the value beyond a ``None``
  test (``if str(entry).isdigit(): return ...``), and a handler with a typed
  (Pydantic) body are not read. The buttons are read only while the app's
  ``MethodButton`` component still fills its request with the raw value of
  each input, as the generated one does.
- ``ruff`` lint, limited to defects that break at runtime (syntax errors, undefined
  names, redefinitions, repeated dict keys, invalid format strings and comparisons,
  ``raise NotImplemented``, a value returned from ``__init__``, a non-string in
  ``__all__``, logging calls whose arguments do not match the format).
  Style rules are not run, and a ``ruff.toml`` or ``pyproject.toml`` inside the app
  is not read. A file ``ruff`` cannot read (rule ``E902``, for example one that is
  not UTF-8) is not a lint finding: it is reported as ``validation: ruff did not
  run (it could not read N file(s), first: …)``, so the result does not claim the
  file was linted.
- Optionally ``tsc --noEmit``, ``cargo check``, ``kotlinc``, ``javac`` and ``go vet``, per
  project (one table, ``COMPILERS`` in ``validation/issues.py``).
  ``javac`` type-checks each Java module (the folder of a ``pom.xml`` or Gradle build
  file, else the workspace) when the server or the run has one, with no annotation processing,
  an empty class path and a 120 s cap; it writes no class file into the workspace.
  A ``javac [<module>]:`` error is a blocker. A module that uses a package it does
  not declare (a Maven or Gradle dependency, which the build server does not have),
  or whose ``module-info.java`` requires a module the JDK does not ship (JavaFX, for
  example), is not compiled, never a blocker: it is reported like a language with no compiler
  (below), and so is any of these compilers but ``tsc`` that times out, cannot start or
  cannot fetch the project's dependencies. ``kotlinc`` compiles ``src/main/kotlin`` of a
  Gradle or Maven module; Kotlin in another layout is reported the same way.

Every import a generated frontend makes is resolved against the files it
actually ships, with no install, no bundler and no shell, so this runs in every
configuration. A relative import that resolves to no file, and a ``.jsx`` /
``.tsx`` file containing JSX in a project that imports no React and configures
no automatic JSX runtime, are blockers: both leave a blank page in the browser.
The JSX rule reports one finding per project, naming the files, since one
config line fixes them all. Another framework's JSX plugin (Solid, Preact, Qwik,
Vue), registered in the Vite config, counts as such a runtime. A project that does not
use React is judged only when it has a Vite config and sets no ``jsxFactory``: other build
tools (Nuxt, Stencil) compile JSX themselves. Import specifiers are read from code tokens, so
the word ``import`` or ``from`` inside a string literal or JSX text is not
an import.
An undeclared package is reported as a warning, because a bundler can still
satisfy it. The JSX rule matters even where build verification is enabled:
``React is not defined`` is a runtime error in a bundle that builds cleanly, so
no build check can see it. A Vite project counts as using the automatic runtime
only when its ``vite.config`` imports ``@vitejs/plugin-react`` and calls it
inside ``plugins: [...]``. Declaring the package in ``package.json``, or naming
it in a comment, does not enable it. Dependencies whose version is ``"latest"``,
``"*"``, ``"x"``, empty or another dist-tag are one warning per ``package.json``,
naming the packages: the install still works, but takes whatever npm publishes
that day, so the build is not reproducible. The warning points at the lockfile
when the project has one and never suggests a version number.

Create forms are checked statically against the backend's ``*Create`` Pydantic
schemas, because the runtime probes drive HTTP and never render a page. Each
finding names the file, the line and the change to make:

- ``api url:`` (blocker) — the API helper builds URLs as ``BASE + path`` and
  resource paths are written without a leading ``/``, so requests go to
  ``http://localhost:8000expense/``.
- ``form create target:`` (blocker) — Create reuses the edit handler with an id
  placeholder of ``'new'``, and the handler picks update whenever the id is
  truthy, so Create sends ``PUT /<entity>/new/``.
- ``form route:`` (blocker) — a New/Create link points to a path that no
  ``<Route>`` declares. The rule is skipped when a route path is held in a
  variable.
- ``form json textarea:`` (blocker) — the form is a single textarea whose text
  is passed to ``JSON.parse`` as the record. A textarea outside the form, or one
  whose parsed text is one field of the record, is not reported.
- ``form field type:`` (warning) — a text input for a field the create schema
  types as a number, date, datetime or boolean. It is reported only when the
  field-to-schema mapping is unambiguous. It is a warning because a user who
  types a valid value can still save.

For discovered TypeScript projects and frontend applications, required checks
that are disabled, unavailable, timed out, or only partially run are recorded as
``validation unverified:`` warnings: *not confirmed* (see :ref:`spec-driven-not-confirmed`).
They never make the run incomplete and are not counted in ``blockerCount``; the
verification report lists them as not confirmed. Optional lint checks remain
advisory.

Checks that execute generated code (the import and runtime probes and the
compiler and build checks) run in the bubblewrap sandbox described in
:ref:`spec-driven-shell-tools`, with no network. Two skip reasons come from
that. *The sandbox is unavailable* means the host could not start it; the check
is skipped rather than run unconfined. *Its dependencies could not be
fetched* means ``cargo check`` needed a crate the run had not already
downloaded through ``run_command``. Both are reported as checks that did not
run, not as defects in the generated code.

A compiler the server lacks (``go``, ``cargo``, ``kotlinc``, ``javac``) is also taken from
the run's own ``$HOME``, where the agent may have installed one: from a ``bin`` folder at
most four folders deep, and only if it starts. It is code the model fetched, so it runs in
the sandbox or not at all.

The runtime checks (the import smoke check, the boot-and-create probe and the
replay of a retained ``test_api`` workflow) report a run that did not happen
(no sandbox, a timeout, a dependency missing from the validation harness, such
as ``httpx``) as ``validation unverified: runtime check (<check>) did not run
(<reason>)``. The auto-fix loop does not spend rounds on them, and the run
ends *unverified*: neither verified complete nor incomplete. A retained
workflow that did not run is kept and replayed on the next source revision,
as is one left for a cancel or the checks running out of time (asked before each
workflow, so a cancel does not wait for the rest to boot);
only a workflow that ran and failed is an ``api scenario:`` blocker; one the
agent retired as replaced (``test_api(action="retire")``) is not replayed. A repair
after which the probe can no longer measure a backend it measured before is
not accepted as "all blockers fixed": that attempt is not kept, because its
tree ranks behind the measured one.

A generated app may need environment variables that its operator sets, such as a secret key or a
database address. When an app does not start without one, the startup checks, a ``test_api`` workflow and the
check that an edit leaves ``sql_alchemy.py`` and ``pydantic_classes.py`` importable run it again with a
placeholder for each variable that its code or its error names. A fault that is still there is the
app's own and is reported; one whose error shows the placeholder or names its variable (it is no number,
no host, not one of the allowed values) is noted as not checked, and the edit is saved. So is an edit
whose import needs a package only the server lacks, such as a database driver.

A variable the app has a default for keeps it, also one written ``os.getenv("X") or "y"``, and one that only
switches a feature on (``if os.getenv("X"):``) stays unset. Any other variable the app reads without failing gets a
placeholder last, when the app still fails with those it needs. If it fails even then, all of them get one, and that
counts only when the app then works. An app that still fails may have got no database address and say so in its own
words, so at the end these variables get one, the address of an empty SQLite database. That counts only when the app
then works, or stops at the placeholder of another variable. An app that starts and has a create or an action that
crashes is run again in the same way. Each entity then has the result of the run where it did best, so a crash that
only a placeholder causes is not reported, and one that is there in every run is.

The same applies when these checks are turned off for the run
(``enable_import_smoke_check=False``): the finding is a warning, not a
blocker. One cause of a probe timeout is found without running anything: a
``main_api.py`` that calls ``uvicorn.run()`` outside
``if __name__ == "__main__":`` never finishes importing, and is reported as an
``application startup:`` blocker that names the line.

A Django project the run delivers (a folder whose ``manage.py`` names its
settings module) is started by the Django startup check (``django_check.py``),
which runs with the other runtime checks: on a scratch copy, in the sandbox with
no network, ``manage.py check``, ``makemigrations`` and ``migrate`` run against a
scratch SQLite database, whatever database the settings name, within 60 seconds
for the three. A Django app may be called ``data``, ``build`` or ``dist``: such a folder is copied too. A command that fails is an ``application startup:`` blocker that
names the command and Django's system check errors (a relation to a model that
does not exist is ``fields.E300``) or the file and line of the exception, so the
run is not completed. So is a module missing from one of the project's own
packages (an import of a file the run never wrote, a ``manage.py`` naming a
settings module that is not there). A package the server does not have, the
time limit or no sandbox is ``validation unverified: runtime check (the Django startup check) did
not run (...)``. The check creates no record: a project that passes is started,
and its *records* class is a limit of its kind (see
:ref:`spec-driven-not-verified`). The backend's requirements install
``django-jazzmin``, the admin theme every generated Django project lists.

When both toolchain validation and shell tools are explicitly enabled, npm is
available, and project dependencies are missing, ``verification setup:`` is
instead actionable. The agent may use its existing authorized dependency tool,
then request fresh validation. Before the final check (``validate_app``, the
end-of-turn check, the findings Phase 2 opens with) it is a not-run note that
names the ``npm install`` to run, never a blocker, and does not hold Phase 2
open. The final check first installs the packages itself where a frontend it builds or
type-checks has none (an agent often deletes ``node_modules`` when it finishes): the
same install as for a generated frontend, under the sandbox rules of ``run_command``,
without package scripts and without writing a lockfile. It blocks only when that install fails. This is a verification-only obligation: Phase 3
does not force application edits to satisfy it. Missing system tools or disabled
permissions remain unverified; ``validate_app`` never installs anything.
Authorized TypeScript checks prefer the project's installed compiler over a
potentially incompatible global version.
Where ``tsconfig.json`` only refers to other projects (``npm create vite`` and Nx write it so), those are
checked too. A project that refers to others itself, such as one for the tests, reads what ``tsc -b`` builds of
them, and the check builds nothing: only its syntax errors, undefined names and missing files are blockers, its
other errors are advisory. That is not done for a frontend with ``.vue``, ``.svelte`` or ``.astro`` files of its own:
``tsc`` cannot read them, so the app's own build judges its types. While packages are missing, a relative import
is a blocker only when its file is missing too.

Frontend production builds are distinct from typechecking. A discovered app's
configured ``npm run build`` is checked only when both toolchain validation and
shell tools are explicitly enabled and its dependencies are already installed.
Before the final check, a build script its repair would rewrite (``"build":
"vite"`` starts a dev server) is listed as not run instead of run.
Validation never installs packages or enables shell access. Configured checks
execute generated build scripts under that explicit permission, inside a fresh
bubblewrap sandbox with no network. A build that needs the network (fonts, or a page that
reads its data while it is built) and has no error of its own is listed as not checked, not as broken. ``CI`` is
not set, so a lint warning does not fail a build that passes for the user. Source is checked before and after execution. Results,
failures included, are reused only for unchanged source and dependency-install
markers during the same run; source changes during a build invalidate its
result. For the build and ``tsc`` the source is every file but Python sources and
the rest of a folder holding a ``requirements.txt`` or ``pyproject.toml`` (unless
it is a frontend's or holds one), for the ``pip install --dry-run`` check its
``requirements.txt``, so a backend edit reuses the frontend's verdicts. The same holds for ``tsc`` (also keyed by the
compiler it would use), ``cargo check``, ``kotlinc`` and the dependency check: Phase 3
re-validates after rounds that edit nothing and after a rollback, and those
passes do not run the same check on the same tree again. A check that did not
finish (a timeout, no sandbox, an unreachable package index, unfetched crates)
gave no verdict and runs again on the next pass. With shell tools
disabled, a separate external build can verify the output, but raw generation
continues to state that frontend build verification is pending.

Once a frontend's build has passed on the current tree, Phase 3, and the
agent's ``validate_app`` when a browser is present, opens its
screens in a headless browser (``validation/ui_probe.py``). Inside the same
no-network sandbox it first creates records through the app's own API with the
create probe described above, into a scratch SQLite database, then boots the
generated FastAPI backend on that database (on every local port the built
bundle calls), serves the build output under its base path (``vite build --base
/app/`` included) the way the delivered app's server serves it, and opens each
screen in a fresh tab: ``/``, every path
the router declares (``<Route path>``, nested relative routes,
``createBrowserRouter`` objects and their ``children``, the scaffold's
``ui_components.json``), then same-origin links found on the opened pages that
match a declared route (any link, when a route's path is computed), which is how
a ``/orders/:id`` screen is reached. A page that is still empty once the network
is quiet is looked at again for up to 3 seconds, so a late first render is not
called empty. At most 25 screens, 15 seconds each and 150 seconds in all for
every frontend of the run together (less when the run has less time left).
The browser's start is inside that total: it is waited for 30 seconds, or
longer for as long as one screen would still have its 15 seconds afterwards,
so a browser that is slow to start on a loaded server is used, and one that
never opens its DevTools endpoint ends the check as ``screens: not run`` no
later than the total. That note gives the seconds the start was waited for:
fewer than 30 means the earlier steps (creating records, booting the backend)
had left the check less, or the check's own process started late. The process
that opens the screens is given the time of day at which its time ends, set
when it is launched, and never more than the time it was given: when it starts
late on a loaded server it has that much less, and it still writes its own
report before the check's limit stops it from outside. When nothing is left
for the browser, the note says what used the time (``no time was left to
start the browser: the check's process started 35 s after it was launched and
the backend had not started after 13 s``, or ``no time was left: the check's
process started 48 s after it was launched``). Those steps run one after the
other on purpose. On a
server that has too little CPU for the check within its 150 seconds, neither
change that was tried opened more screens with a backend behind them: measured
with 24 checks on 0.08 CPU, two at a time, the backend was up in 13 when it
booted alone and in none when the browser started beside it, and three at a
time a boot cut short for the browser's sake opened 1 screen where the full
boot opened 3. A check on such a server ends as ``screens: not run``, with the
reason: the browser note, one of the two ``no time was left`` notes, or ``the
time limit stopped the check before it opened a screen``. A check that was
stopped before it opened a screen is always ``screens: not run``, never a
warning, so it is tried again on the next validation round. ``timed out after
Ns`` (``timed out after 135s``) is the stop from outside, which now needs the process itself to be too
slow to end in the 15 seconds after its time (fewer when the check had under
20 seconds left at the launch): with twelve checks at a time on 0.08 CPU it
ended 0 of 72 checks in three runs (63 of 72 in the same runs before the
process was given its end time), and the whole check took 137 to 160 seconds,
7 of the 72 over 150, where it had taken 153 to 174, all over 150. No more
screens open on such a server: 0 of 72 before and after. The total is not a
hard limit there: the stop from outside had still not come 7 seconds after its
time when the process ended by itself, and ending the processes and deleting
the scratch folder follow the report.

Nothing is clicked or typed on those visits. Once they are over, the check fills
in and submits the create forms of the screens that showed something
(``validation/ui_probe_forms.mjs``), for at most 60 seconds of the total, shared
between the frontends: each gets an equal part of what the ones before it left, and
at least 15 seconds while that lasts, because no form is started with less than 12.
What happens there does not change what was said about the screens.

A form is tried when the text, ``title`` or ``aria-label`` of its submit button,
or the form's ``aria-label``, starts with ``Create``, ``Add``, ``New`` or
``Save new`` (a sign may come first, ``+ Add book``, or the name of an icon font's
icon, ``person_addNew guest``). It is not when one of these, or its ``id``,
``name`` or ``role``, says search, log in, sign in, filter, edit, update, delete,
remove, destroy, cancel or reset, also in the plural, or when it has a password
or search field. The submit button may be disabled at first: the form is sent
once filling in its fields has enabled it. Text a form already holds is kept, and
so is a choice already made.

On a screen that shows no such form, the check presses a button (``button`` or
``role="button"``), or a link that only changes the page's query, whose labels say
the same and which is outside a form, a table, a list item and a ``nav``. It tries
the first form that opens. Beside a create form it presses none, because it could
take the one for the other. After a refusal it also presses such a button inside
the form that does not submit it (``Add line``) and sends the same form again; that
form may save the added part first. A form such a button opens is left alone. No
other control is touched. At most three forms or four of these buttons are tried
per screen, each in a fresh tab and found again by its labels and the types and
names of its fields, because a saved record can add others before it. The same form on
every row or card is tried once.

The forms are tried in a browser context of their own, whose every request goes
through a proxy of the check. It passes what is addressed to the web app or to
the backend started for this check, on the ports the check itself bound, a
WebSocket included, and drops everything else, whichever tab, new window or
worker sends it: another program on this machine receives nothing. Service
workers cannot be installed there, and downloads are refused. When the browser
does not use that proxy, nothing is filled in or clicked.

A form is judged by the ``POST`` requests its submit button caused: those whose
call stack leads back to that click, and the page load of a form without a
script. Requests the screen sends by itself, while loading, on a timer or while
a field is typed in, do not count. Of several date or time fields each gets a later
value than the one before. A form that is refused is submitted once more in a fresh
tab with digits in its fields, the last choice of each list and the latest date
first, because the first values can be what was wrong (a number an existing record
has, letters where digits belong, a pair of records that exists, an end field that
stands before the start).

A refusal is a warning only when it cannot come from the values the check used:

- a 500 whose traceback names an error of the backend's own code: a name, an
  attribute, an argument or a key of the request that does not exist, a database
  column that does not exist, or a required column the form does not have. Not when
  the error quotes a value of the form, is about a record that was not found
  (``None``) or is SQLite refusing a text as a date, which another database takes.
  A key counts when the failing line reads it from a variable (``body["title"]``) or
  from ``request.json()``, not from ``os.environ``, another attribute, a variable
  whose name ends in ``config``, ``settings`` or ``env``, or what a call returned. Without a
  traceback only an answer that names such a column counts;
- a 404 that says there is no such route when the backend declares none for that
  path, a 405 and a 415;
- FastAPI's own list of errors (400 or 422) when it says a field is missing or has
  another type. Not when the request has ``null`` or nothing where the page could not
  read a number or a date, or when the page can still supply the missing field:
  through a control of the form that the check does not use (a picker, stars), whatever
  its label says, through a suggestion, something the form names without a field for
  it, or a field or a record to choose outside the form, in a part of the form that is
  not on the screen yet, or from the signed-in user.

A saved record that shows only after a reload is a warning only when everything the
page showed outside its forms and buttons before the save is still there, no
request is still running, no new button came with the save (``Saved. [Done]``), the
dialog the form is in is closed (an element marked as a dialog, or one with a fixed
position that a pressed button opened), and the page set no timer above 2.5 seconds
before it that can be what refreshes it. A
timer of up to 30 seconds that the save itself set is waited for, as long as the
12 seconds of the tab allow.

One ``not checked:`` note per frontend says that create forms were left out. It
is given for:

- a form whose labels do not tell what it does (``OK``, ``Save``, another
  language), or that says both, such as ``Create account`` with a password;
- a button that says it creates something and is not pressed, because it is
  disabled, in a table, a list item, a ``nav`` or a form that is not tried, on a
  screen that already shows a create form, or has another label that says
  something else (``New entry`` with the tooltip ``Search first``);
- a button that opened no create form;
- a form whose submit button stays disabled, or that the browser finds invalid,
  once its fields are filled in;
- a form that sent no ``POST`` that was answered, which includes a save that a
  script starts only after its framework re-rendered (an effect), because it
  cannot be traced back to the click;
- a form with some requests accepted and others refused, or a refused one with a
  field the check cannot fill (a file, a read-only date, a select with no option,
  a custom picker, a canvas or a frame, a text that asks for a date, a time
  or a format such as ``DD/MM/YYYY``);
- a refusal that can come from the values, or that the backend gives in its own words
  (``At least one item is required``): a duplicate (409), a rule only the backend
  checks, a login (401, 403), any other 5xx, and any form tried after the backend
  stopped;
- a form that was refused on the first try and whose second try could not be judged;
- a saved record that shows only after a reload while the page is on another view, can
  refresh itself later, waits for a message or the form's dialog to be closed, or has a WebSocket that is
  not connected: one the web app's server would have to forward, or one of another
  service, is not reached here;
- the same form on a further row or card;
- a page with such a form or button that did not go quiet, forms beyond the limits
  above, and forms whose turn did not come.

When the time ran out before every screen was looked at and no form was left out until
then, the note says ``some screens for create forms`` instead.

Left alone without a note are:

- a form that only says it searches, logs in, filters, edits or deletes;
- a form or a button that appears later than the check looks at the screen, 0.4
  seconds after the page last loaded something, such as one behind a timer;
- a second form that one button opens, and a link to another address;
- a button that does not say it creates something, such as a lone ``+``, any
  other element that reacts to a click (a ``div``, an ``<input type="button">``),
  and a form that appears only after using one of those, such as a tab;
- fields outside a ``<form>``, and a form without a field or a submit button,
  unless a button there says it creates something;
- pages behind a login, and an app without a backend.

The delivered server is read from the output
(``scaffold_repair.delivered_api_routes``), not from the Vite dev server, whose
``server.proxy`` only ``npm run dev`` applies:

- BESSER's frontend image (the scaffold repair's ``frontend/Dockerfile``, or the
  one the next sweep writes) serves the build with nginx and forwards the paths
  of ``server.proxy`` in the Vite config to the backend service
  (``frontend/nginx.conf``). A key forwards its own path and everything below
  it, never a string prefix as in Vite, so an API path ``/note`` does not take
  a ``/notes`` screen; a ``rewrite`` that removes the key (``path.replace(/^\/api/,
  '')``) removes it in nginx too. Only ``server.proxy`` is read, never
  ``preview.proxy`` or a commented-out one; a ``ws: true`` entry also passes
  the WebSocket upgrade, and request bodies up to 25 MB pass (nginx's default
  is 1 MB). An entry nginx cannot forward the same way (a
  RegExp key, a key that is not a plain path, another rewrite, a target other
  than the local backend, a ``server.proxy`` that is not an object literal)
  gets no location and a ``screen warning:`` naming it. The ``nginx.conf`` is rewritten
  from the Vite config while its first line is BESSER's marker; without it the
  file is the user's, and the check reads it.
- A frontend ``Dockerfile`` of the author's own is read too: the nginx config
  it copies (prefix and exact ``proxy_pass`` locations), or nothing forwarded
  when it serves plain files (``serve``, ``http-server``; the web app
  generator's image is one, and its bundle calls the API by ``VITE_API_URL``).
  A ``COPY`` source is read from the build context (the compose
  ``build.context`` when a compose file builds the image), and a ``COPY
  --from=<stage>`` copies from a build stage, which the check does not read.
- The delivery is unknown when the check cannot fully read the nginx config
  (BESSER's ``nginx.conf`` without its marker included): a ``proxy_pass`` (or
  another ``*_pass``) outside a plain prefix or exact location (a regex or
  named location, a variable, a block such as ``if`` inside the location), a
  ``rewrite``, an environment-variable template (``${...}``), or a source that
  is a folder or not in the build context. It is unknown too when the app
  reads ``VITE_API_URL`` and the image build gets a value for it: the check's
  own build had none, so its calls are not the delivered app's. The compose file
  the Spec-Driven Agent writes passes ``http://localhost:8000``; the web app
  generator's passes none.
- Any other path the build does not hold gets ``index.html`` (``GET``) or 405
  (another method), as nginx's ``try_files $uri /index.html`` does. When the
  delivery is unknown (no image and none the scaffold repair writes, or one of
  the cases above), the check answers page loads with ``index.html`` and other
  paths from the backend, as before, and says so in one ``not checked:``
  warning naming the data requests it sent that way and why. An unchanged
  ``serve -s`` image of an earlier run counts as BESSER's (the sweep replaces
  it) only while the compose file is BESSER's too: nginx needs its ``backend``
  service to start.

Absolute API addresses (``http://localhost:8000``, or port 8000 of the host the
page was opened on, as ``VITE_API_URL`` and its fallback give them) reach the
backend directly, as the compose file publishes it.

Every finding but two is a ``screen warning:``: it does not block, count as a
blocker or go to repair, on a fix run too. The first exception is ``screen
crash:``, a blocker: every screen the check opened, when it opened all it meant
to, threw an uncaught error while loading and showed nothing, for a reason of
the app's own (not a backend or an external script the check could not reach),
so the app is a blank page wherever it is opened (an ``AuthProvider`` never
mounted, a ``<BrowserRouter>`` inside another). It names the error, the routes
and their page files. One failing screen among working ones stays a warning. A
repair that leaves the screens unchecked (the build fails, the check does not
run or stops early) does not count as retiring it. The second is ``screen api
route:``, a blocker: none of the screens' data requests (fetch, XHR,
EventSource) reached the backend, so no screen gets data. Either
the delivered server answered them with ``index.html``: the finding names the
requests and the server, and says to list the paths in ``server.proxy``
(BESSER's image) or forward them in the author's server, or read the API address
from ``VITE_API_URL``. Or they asked an address no public service can have (a
private, link-local or reserved address, a name without a dot, ``.local`` or
``.internal``) only for routes the backend's OpenAPI document declares, with the
backend up and every screen opened: the finding asks for ``VITE_API_URL`` in every
request, and for that address in ``.env.production`` when the user wants it by
default. An address a ``.env`` file of the build holds, a public host, and the
app's own machine (``localhost``, ``*.localhost``, loopback) are never reported.
A repair that leaves the screens unchecked does
not retire this finding either. A finding names the route
and, when the router names it, the page's source file:

- a page that showed nothing (no text and no visible control anywhere in the
  body, portals included), with what it was opened with: no signed-in user (or the
  administrator, see below), and the check's sample records or an empty database;
- an uncaught exception, said apart for a page that still rendered;
- React Router's default error page, which hides a render error from the
  exception log, and console errors;
- a 5xx from the app's backend, a 4xx, a request to a local address nothing
  answers, and a page that did not settle (a request still open, or a fetch
  loop);
- a data request the delivered server answered with ``index.html`` instead of
  forwarding it to the backend;
- a created record that the API lists but whose text is not found in the page
  text or form fields (input and textarea values, select options) of any opened
  screen, naming the screens that load its list route, or saying that none
  does. The create probe's own text samples (``p3-order-title``) are the markers
  looked for; a value drawn on a canvas or shown only as an image is not seen;
- controls outside the screen of a phone. Once a page was read, its tab is made 390 px
  wide, without loading the page again, and the links, buttons and fields whose larger
  part lies beyond the right edge are named with their pages, in one finding for the
  whole app. Not counted: a control in a box of its own that scrolls sideways (a wide
  table's; the area that holds the page's ``h1`` or is its ``main`` is not such a box),
  one placed outside on purpose (a closed drawer, a submenu not opened, a carousel's next
  slide), and a wide page whose controls can all be reached. Only the right edge is
  looked at: controls beyond the left one, as on a wide right-to-left page or in a menu
  aligned to the right, are not reported. A page that does not answer within two seconds
  at that width gets a ``not checked:`` warning;
- a create form whose save was refused for a reason the values the check used cannot
  be (see above), with the status and, for a FastAPI 422, the required fields the
  request does not have. It does not block and starts no repair. A form that works
  can still get the warning when its page gives no sign of what else it needs, such
  as a value chosen on another screen;
- a create form that saved a record the page did not show within 2.5 seconds but
  did once it was loaded again. A page that does not show the record after that
  either is not judged, nor is one whose form had no empty text field, because the
  check looks for the text it typed.

In an app with BESSER's accounts (an ``accounts.py`` with the table ``besser_account``)
the check signs in as the administrator, whom the create probe made, and opens the screens
and submits the forms as that person. Before that it opens the first screen once signed out,
where people sign in. When it cannot sign in, a ``not checked:`` warning says that it
saw only the page to sign in on. An app with a login of another make is opened signed out.

A warning that starts with ``not checked:`` says what the check could not look
at, not what the app does: a 5xx "in the sandbox (no network there)" when the
backend's log for that screen shows a connection or name-resolution error, a
screen the check could not finish, a backend that did not start for the check,
the time limit stopping it, and records it could not check (its sample was
refused or needs a record it could not create first, the record has no text
field, its only text is optional or a link and no opened screen shows it, its list
route needs a parent record, or the API lists it only to a signed-in user).

A screen that threw and showed nothing, for a reason of the app's own, is also
written to the trace, under the ``screen_blocker_candidates`` key of the
``phase3_screens`` phase's exit, so the precision of a per-screen rule can be
measured on real runs before one screen blocks anything.
``screens: not run (reason)`` -- no browser, no Node.js, no sandbox, no build
output, or the check turned off -- is a note that does not withhold verified
completion.

The browser is a Chromium-family binary found on ``PATH``
(``chromium-headless-shell`` in the worker image), driven over the DevTools
protocol by a Node.js script that uses Node 22's built-in WebSocket; nothing is
downloaded. WebGL runs in software (SwiftShader). CORS is not judged, since the
deployed origins are unknown, and host names other than ``localhost`` and
``*.localhost`` resolve to nothing. The pages are opened at ``http://localhost``. Results are reused for an unchanged tree; a check that did not run is
tried again, and a check stopped midway keeps the screens it opened. Its time
shows in the trace as the ``phase3_screens`` phase.

Generated create probes use distinct fixture values and native association-link
payloads. Required date and date-time fields get later days in the order they
are declared (a start before its end), and a retry reverses that order; a
date-time is fixed per day and instance, not read from the clock. A
legitimate 4xx rejection of guessed data is **unknown**, not proof that every
valid request fails. An unresolved create probe can be discharged by
a current-revision ``test_api`` scenario on the same backend in which the app
booted and a successful ``POST`` to that endpoint (a path its route template
serves: ``/order/7/line/`` for ``/order/{order_id}/line/``) is followed by a
successful ``GET`` of that path (or a path under it) returning the same record:
the same ``id`` and at least one other equal, unredacted scalar field. The
scenario as a whole need not pass; a failing negative check in it does not
discard a create that was read back. Health responses, an isolated
200, stale results, and evidence from a different route/backend do not qualify.
An ``action unverified:`` finding is discharged by a passing current scenario
whose 2xx ``POST`` called that action route, unless the response body was cut at
the report's size limit or is a failure envelope: no record ``id`` and an explicit
flag that the call did not act (``success``/``ok``/``result`` false, an
``error`` or ``detail``, ``"status": "error"``), at the top level, in a wrapper
object or in every item of a list. A record in any state, such as an offer
returned with ``"status": "rejected"`` by its reject action, shows the action ran.
Observed server crashes remain failures even if another scenario passes.
After each create that answered 2xx with an id, the probe reads the record back:
a ``GET`` of its item route (``/<name>/{id}/``) and of the collection route OpenAPI
declares on the create path. A 5xx (or an exception the app raised) on either is
a ``read contract:`` blocker, an observed failure like a crashed create, with the
handler that served the read as its fix site. Any other refusal of the item read
leaves the create ``create unverified:`` (an item route may serve its owner only,
or look records up by another field than the id), unless the collection read
answered 2xx with the record's id in it. A read refused 401 or 403 is retried
signed in through the app's register/login
routes, as a refused create is. A collection route that refuses without a server
error (a required query parameter, a 404) is no finding.
As its last step the probe creates one more record per class, sends its own create body
to the ``PUT`` of the item route and then deletes it. A 5xx on either is a
``read contract:`` blocker that names the method; a refusal (4xx) is not reported,
since it may be a rule of the app.
Last, the probe tests the model's OCL invariants (``invariant_rules.py``). An
invariant the FastAPI scaffold enforces in its ``<Name>Create`` schema (one
attribute against a literal, such as ``self.capacity > 0``, a compound of those,
or a comparison of the class's own attributes, such as ``self.checkIn <=
self.checkOut``) is sent as a create built like the one the app accepted for that
class, with only the rule's attributes changed to values that break it; the
values are found by evaluating the generator's own validator expression on a few
candidates. A rule of an abstract class is sent to each subclass with a create
route. The app passes when it refuses that create, the class's ``/count/`` stays
the same, and the same create without the violation succeeds. Accepting it,
refusing it but storing the record, or answering 5xx while the same create
without the violation succeeds is a ``rule:`` blocker naming the route, the rule
and the input. An invariant the generator leaves to the app's code (one across a
relationship, or rejected by the OCL converter), one no candidate breaks, one
that is not evaluated, one of a class the probe could not create, one whose create is refused with and without
the violation (an overlap or duplicate check), and one past the check's
20-second budget are ``rule unverified:``. The
evaluation runs in the worker process, so a rule is evaluated only when every
``+``, ``*`` and ``%`` in its validator expression has number operands (number
literals and ``int`` or ``float`` attributes) and it has at most 32 arithmetic
operations: ``self.title * 3 <> 'x'`` or ``self.title + self.title <> 'x'`` is
not evaluated. An integer literal in such arithmetic is at most 10\ :sup:`30`, and
a ``matches`` pattern is run only when it is at most 2000 characters and an
estimate of its matching steps on a one-character value is small: nested
counted repeats such as ``(?:(?:x?){300}){300}``, many nested ``(...)*``, and a
``re.fullmatch`` typed into the rule itself are not evaluated. The generated
validator and the editor's OCL check accept such a rule as before. Only
creates are tested, and only on the FastAPI backends the probe drives.
The probe drives only entity creates: a ``POST`` whose body is ``<Name>Create``
where ``<Name>`` is a mapped ORM class the model does not mark abstract. A
``*Create`` body whose handler writes no table (a signup or login form) persists
no record to read back, so it is listed in the probe report as
``skipped_non_entity`` and produces no finding. When the handler writes one
table under another name (``NoteCreate`` stored as ``NoteRow``) the create is
probed as that table; when it writes several, it is reported as
``create unverified:``.
When a request is refused with 401 or 403, the probe logs in once as an
account it registers itself, as any visitor could, and never overrides the
app's authentication dependency. It registers and logs in through the app's
unsecured register/login routes (OpenAPI paths such as ``/register``,
``/login`` or an OAuth2 ``tokenUrl``; a templated path such as
``/room/{room_id}/register`` is not one). It fills the username, email and
password, plus any other required field that is plain text or a number (a
name, a phone number, an age, a study group; a date of birth gets a past
date), and ticks a required consent box: a boolean whose name contains at
least one of the words terms, tos, eula, consent, privacy, gdpr, cookie(s),
legal, newsletter, marketing, remember, adult or age (or an age: "over" and
a number, or a number and "or older"), and whose other words are only
numbers, the words is, has, i, accept(ed/s), agree(d/s), to, the, of, and,
opt, in, confirm(ed), me, over, read, given, signup, user, data, processing,
acknowledge(d), agreement, confirmation, have, or, older, and the words
policy, conditions, service or use right after terms, tos, eula, consent,
privacy, gdpr, cookie(s) or legal (or after "of"/"and" following one)
(``terms_accepted``, ``termsAndConditions``, ``terms_of_service``,
``privacyPolicyAgreement``, ``consent_given``, ``over_18``,
``is18OrOlder``; not ``is_confirmed``, ``has_policy``, ``use_privacy``,
``privacy_officer`` or ``bypass_age_check``). A staff flag named by a
consent word alone, such as ``is_marketing`` or ``newsletter``, is ticked
too. It does not use a route that
requires any other boolean, an enum/``Literal``, an object or array, a number
that references another record or names a rank (a name ending in ``_id`` or
``Id``, or with the word level, tier, rank, grade, clearance or plan, such as
``group_id`` or ``access_level``), or a field named like a privilege: a field
whose name contains the whole word role, admin, administrator, superuser,
staff, permission, scope, privilege, manager, owner or moderator, or the words
account type or user type, in snake_case, camelCase or kebab-case (``is_admin``,
``userRole``, ``account-type``; not ``parole_officer``). Those choose what kind
of account it gets. If registration fails, it still tries the login route. If
its logged-in account is still refused, the finding quotes
the app's answer: a 403 means the route needs a privilege or a step the probe
does not take, such as a CSRF token. A login form that needs a fixed value,
such as ``OAuth2PasswordRequestFormStrict``'s ``grant_type=password``, is not
filled; the finding quotes the 422.

A login counts only when the refused request then gets past the 401/403. A route
that refuses the account too says nothing of the other routes, so the same login
is tried again on each later refusal. When that route is the generic create of
an entity with a row that holds the value the probe's account logs in by, the app
opens accounts by signing up: that row (read from the probe's own database) is the
entity's record, the verdict is ``registered`` and not a finding, and the creates
that need such a record use it. The app must know the account: a route accepted
it, or refused it with another answer than its credential with an altered end
gets. Of several such entities only those with a column the login asks for
count. An app whose database the probe cannot read so (an async engine) gets no
such verdict. The
report keeps the first refused request and its status under ``auth`` (evidence
that authentication is enforced), with the account used. An app that never
refuses a request receives no login requests. When no login works, the refused
creates stay ``create unverified`` and the finding gives the reason; a
``test_api`` scenario that logs in, creates and reads back the record settles
them, as above. Saved scenarios are never replayed to log the probe in, so its
result depends only on the source.

In an app with its own unsecured register and login routes, the probe then
checks the account table, the table the register route creates. Each ``PUT``,
``PATCH`` and ``DELETE`` under that table's generic create path gets a fresh
record. A write that answers 2xx to a request with no credentials is reported as
``open account writes: <backend>: PUT /user/{user_id}/, DELETE /user/{user_id}/
changed a User record for a request with no credentials, in an app with its own
login (POST /auth/login)``. When the anonymous write is refused, a second account
the probe logs in through the app's own routes sends the update with a new
password and a new value for a privilege-named field. If a later read of the
record shows the new privilege value, or logging in as that other record with the new password
succeeds, it is reported as ``open account writes: <backend>: PUT
/user/{user_id}/ let one logged-in account change password, role of another User
record``. Both are warnings. A ``POST`` is never reported, since an open create
is how a visitor signs up, and an app without register and login routes is not
checked. The second account is registered under its own username and email,
after the probe's own account, so it is never the app's first account or an
admin, and a privilege counts as changed only when a later read of the record
shows the new value. If the second account cannot log in because the app raises
an error, the report records ``account_writes_not_checked`` and keeps every
other result.

.. _spec-driven-authorization-check:

Authorization check
-------------------

For a backend with accounts, a second check
(``validation/authorization_probe.py``) asks what one account can do to
another's records. It runs when the probe got past a login wall, and also when
no create was refused but the backend's source names a registration route. It
boots the app the same way and uses only its public HTTP API: it registers a
first account (an app may make that one an administrator), then accounts A and
B, through the app's own routes, over https so that a login kept in a
``Secure`` cookie is followed. It overrides no dependency, forges no token and
never opens the database.

Every finding is a **warning** in the run's report, stated as what was observed.
None is a blocker: none withholds verified completion, and the check runs only
in the Phase 3 sweep, so the agent's ``validate_app`` never shows them. From
outside, a designed feature (a shared workspace, a role, a link the request asks
for) can look like a hole; the user decides. The findings that show their effect
also go to Phase 3's repair, beside the blockers: a record of A's changed,
deleted or locked by B, a password set and then logged in with, a password or
its hash returned to other callers, and a write that took the records' own body
from a caller who is not logged in where another such write of those records
refused that caller. The repair is told to require the app's login and
ownership on the route and to keep the route. Its attempt is kept or rolled back
like any other, comparing blockers with blockers: these findings decide only
between two trees with as many blockers, so closing one never pays for a blocker
added, and a blocker fixed is kept even when the record it lets the check create
shows more findings. A finding the check could not look for again (it did not
run, or two accounts could not be opened) is not counted as repaired, and one
that survives the repair stays a warning.

Account A creates one record of every entity it can, through the entity's plain
create route. Account B then sends every update method (``PUT`` and ``PATCH``)
of each record; a reference to an account in B's body names B itself, since an
app may refuse a request made in another account's name. Where B is refused
(401, 403 or 404), A sends the same update with the values its record already
shows: only when A is allowed is the refusal a rule of the app, so a route that
refuses every caller is not one. B also sends the routes under each record: a
route whose tail names a relationship links another of A's records to it (since
attaching one's own record, as a like or a vote does, is what such routes are
for), and any other route is sent only when it takes the record's own create or
update body, since an action with a body of its own (a rating, a vote) is what
other accounts are meant to send. Then every other entity's create and update
with A's record in each relationship field whose foreign key is stored on A's
record, and the single and bulk deletes; a single delete that refuses B is a
rule too. A reads its record back after each request, and that read-back is the
result: a request counts only when a field now holds the value B sent under
that name, a link now points at B's record, the record is gone, or A is refused
its own record right after B's request was accepted. A timestamp, counter or
derived value that moved on its own does not count. A password is stored
hashed, so it never reads back as sent: it is judged by its effect. A caller who
is not logged in, then B, sends a new password for a third account through the
account record's update routes, keeping that account's other values, and the
account then logs in with it through the app's own login route; it counts only
when that login was refused just before the request and accepted after it. A's
own account record is tested last. A caller who is not logged in sends every write route a valid
request and reads every ``GET`` route, and an account that deleted itself sends
its old token again.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Observation
     - ``authorization:`` warning
   * - B changed, linked or deleted A's record through a route, and the app
       refused B on that record elsewhere (an update A may make, or for a
       delete, the single delete)
     - ``another account could change Task.project_id through POST /project/;
       PUT /task/{task_id}/ refused that account``
   * - B changed or deleted A's own account record, or A can no longer read it
       after B's accepted request; a route the probe already reported as
       ``open account writes:`` is not repeated
     - ``another account could change Member.email through ...; Member.email
       identifies the account``. Only an e-mail, username, password or phone
       field, or an owner locked out, is described as touching the account
       itself
   * - B changed or deleted a record on which the app refused B nowhere
     - nothing: shared data, or a record locked for everyone
   * - A caller who is not logged in, or B, set another account's password
       and that account then logged in with it
     - ``a caller who is not logged in could set an account's password
       through PUT /user/{user_id}/, and that account then logged in with the
       password sent``
   * - A write route that takes its records' own create or update body
       answers a caller who is not logged in with success, where another such
       route of those records refused that caller (a generated bulk create
       beside a single create that requires login)
     - ``a caller who is not logged in could successfully send POST
       /listing/bulk/, where POST /listing/ refused such a caller``
   * - Any other write route answers a caller who is not logged in with success
       (register, login, session routes and the account entity's own create
       are left out, and so are the account routes the probe already reports)
     - ``a caller who is not logged in could successfully send ...``; only
       the status was seen
   * - A ``GET`` route returns A's email or phone to a caller who is not
       logged in
     - ``a caller who is not logged in could read an account's email and phone
       through ...``, unless the request makes profiles or contact details
       public
   * - A ``GET`` route returns, beside the value A logs in by (its e-mail, else
       its username), a credential field holding a credential-shaped value
       (A's password, a hash or token format, or 20 or more mixed characters)
     - ``... returned an account's `password` to other callers``. A token that
       is no password is left out when the request makes profiles public
   * - A route that refuses anonymous callers accepts the token of an account
       that deleted itself and whose login is then refused (400, 401, 403, 404)
     - ``... still accepted the token of an account that had deleted itself
       and could no longer log in``

What the check did not cover is one ``authorization coverage:`` warning, so that
no finding does not read as checked: it did not run, two accounts could not be
registered and logged in (an e-mail that must be verified first, a role the
sign-up requires), a record could not be set up (each is named with the answer
its create got), or the check stopped at its limits. It sends at most 1500
requests and stops 60 seconds after it started, boot included.

Not covered: a record created in another account's name, many-to-many lists in
another entity's create and update bodies, unlink routes, routes under a record
whose body is not the record's own (actions such as a rating, and method routes),
what an anonymous caller's accepted write changed, and data shown to other
logged-in accounts. Whether the request makes profiles public is recognised in
English only.

.. _spec-driven-model-contract:

Model contract (Phase 0)
------------------------

Before Phase 1, the run validates the domain model with ``DomainModel.validate()``
(the checks listed in :ref:`structural-design-checks`) and records findings as
``model contract:`` blockers. No edit to the generated code can repair the model
it was generated from, so these are reported, not fed to the auto-fix loop, and
they survive every Phase 3 pass.

- Every validation **error** is promoted.
- **Warnings** that make any generated CRUD app unusable are promoted at once:
  mandatory creation cycles, and class names or attribute names that differ only
  in case.
- **Warnings** about what one family of BESSER generators emits are promoted once
  Phase 1 has run and only when the scaffold came from that family: subclasses
  declaring ``id`` (FastAPI and Django scaffolds), class-typed attributes (FastAPI),
  and Python keyword names, empty enumerations, foreign key column clashes and a root
  ``id`` attribute that is not the identifier (Django). A modify run
  knows its scaffold from the seed run and checks everything at Phase 0. Each predicts that the scaffold does not load, so at
  Phase 3 exit it is read again: it stays a blocker while the files the generator
  wrote are unchanged, is dropped once the delivered app started, and is otherwise
  not confirmed (the code was changed and nothing started it).
- Other warnings (inherited members sharing a name, an attribute and an
  association end sharing a name, isolated classes, abstract classes without a
  concrete subclass, parts with several mandatory owners, duplicate
  associations) describe an app that is generated but
  degraded, and stay warnings.

Severities
----------

Findings are classified into three severities:

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Severity
     - What lands here
   * - ``blocker``
     - Syntax errors; dependency conflicts; a Dockerfile referencing a file
       that doesn't exist; unresolvable local imports; an ORM module that
       fails to import or to configure its SQLAlchemy mappers (``mapper
       config:`` — the generated ``sql_alchemy.py`` is imported in a
       subprocess and ``configure_mappers()`` is run, which is the only way
       to see a ``relationship()`` whose string arguments resolve to
       nothing); a requirement the user stated that the code does not
       implement (``requirement:`` — the verbatim request is turned into
       atomic requirements once and each is judged against the generated
       code, with every "implemented" citation re-checked by the harness;
       only behaviour the request states is listed, so a vague request
       yields few requirements or none. The judge cites a list of
       ``{"path", "line"}`` objects, one per source line, and explains in a
       separate note; every citation must be found in the file it names
       and at least one found line must enforce or perform the
       requirement (evidence stored by older versions as one
       ``path: quote`` string is still read and checked the same way).
       A citation is code copied from the
       cited file: a whole line, a statement spread over up to 25 lines, a
       complete call of at least 12 characters or a run of at least 30 from
       inside a line (never from its strings or comment), or the start of a
       line or statement, at least 20 characters, that the judge cut with
       ``...``. An abridged or listed quote ("a ... b", "a; b", "x.py: a and
       y.py: b") passes only when every part is code in the file it names,
       and each part is checked on its own text, so an invented part cannot
       supply the proof. A part that is exactly one or more whole string literals
       of a line (``"Booking end date must be after ..."``) counts beside a part that is
       code; quoted alone it proves nothing, and the note names the line it is in
       when it is a message (it holds a space) or at least 20 characters long; a
       short one-word literal (``"ok"``, ``"admin"``) is found in almost any file and
       counts as code that exists nowhere. A citation that is only a fragment of the cited
       file's code, too short for a line of its own (``<Table id=`` for
       ``<Table id="orders" ... />``, ``title=``), is found but proves nothing, like a part
       of an abridged quote: another cited line must prove the requirement, and the
       fragment does not count as code that exists nowhere. A fragment of at least eight
       characters with a word in it has its line(s) named in the note ("a cited part is part
       of ``x.tsx`` line 6; cite that whole line"), and a verdict whose citations are only
       such fragments counts as misquoted code; a shorter one (``title=``, ``({``) names no
       line. A line of punctuation alone
       (``{``, ``/>``, even followed by a comment) identifies no code and proves nothing.
       A quote that starts or ends inside a string or comment
       is not code. An explanation after a closed statement or element
       ("<Plot /> which renders ...") is not matched. Spacing is not compared, and
       quotation marks are compared by kind, not glyph: ``'``, ``“ ”``, ``‘ ’``, ``« »``
       and the fullwidth ``＂ ＇`` read as ``"`` on both sides, since some models return
       them typographic. Some providers return a citation with its double quotation
       marks left out (``<button type=submit>``): a citation with no quotation mark
       at all that no line matches is compared once more with the file's quotation
       marks removed (a quote that kept some marks is compared with them), and
       locates a line only when exactly one line of the cited file then reads as the
       whole quote; with two or more it is refused, never picked.
       Prose, a paraphrase or
       another file's code leaves the requirement unverified: not confirmed,
       never a blocker (see :ref:`spec-driven-not-confirmed`). A Python
       quote that matches no line is also located by syntax tree, so a
       formatter's wrapping parentheses, adjacent string literals merged or
       split, an ``if``, ``for``, ``while`` or ``with`` header quoted on one line, and a
       statement quoted on one line still match; so does a string split by a formatter
       into ``"..." f"..."`` pieces quoted as one. A quoted
       decorator is located but proves nothing alone; quoted with a ``def``,
       it must be on that definition. A line quoted from the wrong file is
       rejected, and the note names the file it is in. Every citation of a
       verdict must be found. The extraction states what code meets each
       requirement (``met_by``): a declaration (a field, the state a new
       record starts in), a type (the value is one of listed values) or a
       check at run time (a change allowed only under a condition, even one
       that names the initial state); the text's language plays no part. A validation or
       rule requirement not met by a declaration needs a line that enforces
       it, and a column default meets a transition only when a declaration
       does. The editor may send the field with its requirements. A
       requirement without it (from an editor that does not send it, or
       recorded by an earlier run) is read as before the field existed, so
       its verdict does not change: it needs an enforcing line only when its
       text states a constraint in English words ("must not", "at least",
       "positive"), and a column default meets its transition only when the
       text names the start. A Python enumeration, cited
       itself or as the type of a field, enforces a requirement a type meets
       when a field of the same file that the requirement names is of that
       enumeration and its values are exactly the ones the requirement
       lists. With a class model and an agent model, the list also holds
       one requirement built from the models: every intent that creates,
       lists or changes the model's records reads or writes them through the
       app's code (its models, database, API or a helper), while a greeting
       or a fixed fact may keep a fixed reply; the citation is the line that
       reads or writes the records);
       partial requirements with a counterexample (below); a checklist item whose deterministic check fails (an action
       handler still a stub, a requested route the app does not declare, a
       missing frontend; a stub already reported as an ``action contract:``
       is not reported a second time) and unimplemented action contracts;
       a method button that takes its row id from a table of another
       entity; frontend-contract and
       data-contract violations; create forms that cannot save (``api url:``,
       ``form create target:``, ``form route:``, ``form json textarea:``); frontend calls
       whose body or response use contradicts the route (``api call:``); ``ruff`` **F821** / **F822** / **F823**
       (undefined name — the classic "ships green, boots dead" bug) and
       **F811** (redefinition, e.g. an ORM model shadowed by a Pydantic model
       of the same name); per-project toolchain errors from ``tsc`` /
       ``cargo`` / ``kotlinc`` / ``javac`` and a failing frontend production build
       (``frontend build [...]``). By prefix, the blockers are ``Syntax error
       in``, ``Dependency conflict in``, ``... but it doesn't exist``,
       ``frontend contract:``, ``api url:``, ``form create target:``,
       ``form route:``, ``form json textarea:``, ``api call:``, ``data contract:``,
       ``model conformance:``, ``sign-in:`` (the backend and the pages do not agree on
       BESSER's accounts: no backend file calls ``accounts.install(app)``, so the API is open,
       no page uses ``AccountGate``, so nobody can sign in, or the pages use it and the backend
       has no accounts, so nobody gets in), ``model contract:``, ``missing module:``,
       ``mapper config:``, ``application startup:``, ``python contract:``
       (which also reports undefined names, those behind ``from x import *``
       included), ``api scenario:``, ``regression:`` (a modify run's workflow that
       passed on the previous version and fails now),
       ``create contract:``, ``action call:``, ``read contract:``, ``rule:``, ``requirement:``,
       ``requirement partial:``, ``requirement unsupported:``,
       ``action contract:``, ``task incomplete:``, ``verification setup:``
       (dependencies a permitted install would provide), ``tsc [``,
       ``cargo [``, ``kotlinc [``, ``javac [``, ``go [`` and ``frontend build [``. These drive the
       auto-fix loop.
   * - ``style``
     - The ``(+N more ... truncated)`` notes of ``ruff``, ``tsc``, ``cargo``,
       ``kotlinc``, ``javac`` and ``go``, which are counts, not defects. The lint selects no
       cosmetic rule, so no ``ruff`` finding is ``style``.
   * - ``warning``
     - Every other prefix the classifier knows (``KNOWN_FINDING_PREFIXES`` in
       ``validation/issues.py``; a prefix it does not know is not confirmed, below),
       including endpoint-coherence findings (report-only for
       now), ``task unverified:`` (a checklist item nothing closed: no
       passing check and no ``task_list`` done, or the model recorded it as
       ``blocked``, whose reason is shown; the finding says whether the files
       the item names were edited. It is also raised when the model closes
       one of the harness's own items that no other check covers (a modeled
       rule the generators could not enforce, a derived attribute, or the
       initial value of a derived enumeration attribute; they are marked when
       the checklist is seeded, so a run resumed from a checkpoint written
       before that mark existed does not report them) on its word alone. A
       passing workflow verifies the first two, closed or not: a step that
       expected a refusal and got one whose body names the rule, and a read, on
       the class's routes, of each derived attribute with a value other than
       null and its default that no request of the workflow sent. An edit does
       not seed again a rule item whose identical text the previous run verified,
       and records it in the recipe's ``settled_checklist_items`` for the next edit. It is
       not confirmed (below); on a fix run it is not promoted to the reported
       failure even when it names the reported entity. A
       missing behavior behind it is still caught by the build, startup and
       create checks and by the requirements judge when the request states
       it),
       ``form field type:``, ``sign-in notice:`` (this run took the sign-in out of the app,
       as its login component went, so its data is open; or the app offers Google or
       Microsoft, and the backend's service in the Compose file does not pass on the
       variables that needs, or no README names them), ``agent left out:`` (the project has an
       agent diagram, and the web app generator's output has no ``agents``
       folder because it was generated when no screen held an agent
       component; read from the files, so a modify run that changes the GUI
       without regenerating keeps it; the run report lists it as not
       checked), ``diagram link:`` (the app's ``sql_alchemy.py`` holds one record
       at an association end the class diagram draws with several, or several at
       one drawn with one. Left out when a requirement carries the user's own
       words for that change: the requirement extraction and the planner are
       shown the associations with their multiplicities, and the drawn ones
       stand. A SQLAlchemy backend only), ``not delivered:`` (a file in ``deliverables/``, or one the app's code
       opens in a build folder, that the delivery lacks: the run did not build
       it, it is too large, or it is or may hold private data. The run
       report lists it as not met and it stays an open item. Not a blocker:
       the app may still work, and a repair round could not always build it;
       that a requested file is missing is the
       requirements judge's to block on, which is told the built files the
       delivery holds), the
       model-derived acceptance matrix (with
       a GUI model whose screens bind at least one class, a class no screen
       offers to create, through a table with action buttons, a form or a
       create button, is not asked for a create path; it reads script source
       only, so an app whose pages are in other files (templates with a form that posts to its
       server, naming the class when the app also has scripts, Vue or Svelte components, ERB, Blade, Razor or JSP) gets one
       "did not run" note instead of per-class findings, and a class
       whose page renders a shared component, handing it a value, that posts to a
       path held in a variable it cannot trace is listed as not resolved, not as
       missing; a page named for a class creates that class only), ``entity coverage:`` (for an ``other`` target used through screens, the
       judge also checks that every entity can be created, viewed, edited and
       deleted, since the acceptance matrix only reads web routes and pages;
       like the matrix it is reported, never a blocker. Abstract classes are
       left out, at most 20 entities are listed, and the check is skipped
       when a BESSER generator built the base, such as a BAF chatbot or
       Python classes), ``requirement out of
       scope:`` — a UI requirement on a run that neither has nor asked for a
       frontend, which a backend-only output has no files to satisfy —
       ``authorization:`` and ``authorization coverage:`` (see
       :ref:`spec-driven-authorization-check`) — and the findings that are not
       confirmed, below.

.. _spec-driven-not-confirmed:

Not confirmed
~~~~~~~~~~~~~

Severity follows the kind of evidence. A **blocker** is an observed failure (the
code does not parse, import or build, the app does not boot, a request returned a
server error, a workflow or read-back failed, a modeled operation answers HTTP
501), the judge's own verdict that a requirement is ``missing``, or ``partial`` with a
counterexample that names a route the app declares or a page calls, or a file it has (below),
or a citation the verifier refuted (``requirement unsupported:``, below).
A finding that says a check reached no conclusion is **not confirmed**: a
``warning`` that never makes the run incomplete, is not counted in
``blockerCount``, is never sent to repair, and is listed for the user in the
verification report and ``BESSER_GENERATION.md``. Its prefix decides, whatever
severity a finding was built or stored with:

- ``requirement unverified:`` — the judge said the requirement is implemented and
  its citation could not be located in the code (a quote that differs from the
  file, a line cut short, the right line named in the wrong file), the judge
  itself answered unverified, the judge answered partial without a counterexample
  that shows the gap (see below), or the judge, the requirement extraction or Phase 3
  did not run (stopped, or out of time or budget);
- ``create unverified:`` and ``action unverified:`` — the probe's own guessed
  request was refused (a 4xx, a login it could not pass, a record it could not set
  up), or the record it created could not be read back by id without a server
  error (a 401, 403 or 404) and its list did not show it, and no ``test_api`` scenario settled it; ``runtime unverified:`` is the same
  finding once no scenario did;
- ``rule unverified:`` — a model invariant no request tested: the generator does
  not enforce it in the Create schema and the probe cannot evaluate it, or the probe could not build or send a
  create that breaks it (see the runtime probe above);
- ``validation unverified:`` — a required check did not run (a runtime check
  without a sandbox, a judge that returned no verdicts, a build that timed out),
  and the runtime gate's "no runtime evidence at all" when nothing started the
  app on the delivered tree;
- ``task unverified:`` — a checklist item no check and no ``task_list`` close
  settled, a model action's item whose handler is implemented but that no
  passing ``test_api`` scenario on the final source called, or items the agent
  closed on its word with no passing ``validate_app`` or ``test_api`` of the
  source it closed them on, before or after the close;
- ``open since the previous version:`` — on a modify run, a defect the previous
  version already had (see :ref:`modifying a previous run <spec-driven-modify-mode>`):
  not this run's to repair, and the app is not verified while it is open. A
  workflow that passed on the previous version and fails now is not in this list:
  it is a ``regression:`` blocker, repaired in Phase 3 (see
  :ref:`the recipe <spec-driven-recipe-size>`);
- ``regression to confirm:`` — no check emits it any more. It is that workflow as
  a run saved before the ``regression:`` blocker recorded it, and a modify run of
  such a run still reads it as it was then: not confirmed, never a blocker;
- a finding whose prefix the classifier does not know (none of
  ``KNOWN_FINDING_PREFIXES`` in ``validation/issues.py``, and no ``... but it
  doesn't exist``): a ``warning``, logged at warning level, counted in
  ``notConfirmedCount`` rather than passing as a plain warning that counts
  nowhere. One stored as a ``blocker`` stays a blocker. Under pytest it raises
  ``UnclassifiedFinding`` instead, so a new prefix cannot ship unclassified:
  give it a row in ``_classify_issue`` and an entry in that tuple;
  ``tests/spec_driven_agent/test_finding_default.py`` checks every prefix of the
  validator modules (``fixtures/calibration/finding_prefixes.json``) is one.

``requirement unsupported:`` is the judge saying implemented while the verifier
found the cited code does not do it: every line it cites was found whole and none
is an implementation (an action body or implementation still a stub, a validator
that returns its input, a comment, docstring or ``pass``, a Python file that does
not parse), or a cited file does not exist and its quoted code is in no file of the
app, not even nearly (a paraphrase of a line that exists is a misquote). A
declaration (a column default, a ``column_property``) and an import (the rule may be
in what it imports) are never refuted: they can be the implementation. That is evidence of
a defect, so it is a blocker the repair loop works on, counted like a
``missing`` verdict, and the report lists it as checked and not met ("the code the
check was pointed at does not do this"). Like the judge's own verdicts it does not
make the run incomplete. Its message asks for the behaviour, not for a citation:
any working line would verify, so a refuted citation cannot be replaced by the
agent's; the requirement is judged again on the changed code. A line that only
declares data where a rule must be enforced stays not confirmed: on recorded runs
those citations were real code doing the job across several lines.

Known limit: the check reads only the lines cited. A no-op validator cited for a rule
that the same class enforces another way (the field's declared type validates the
value) is refuted all the same: telling such a type from one that does not enforce
the rule would take knowledge of particular types. The refuted verdict is judged once
more on that revision, with the cited file shown whole and the reason its citation was
rejected. It stays a blocker when that answer again says implemented citing nothing
but such lines, says missing or partial, or does not come back; citing the enforcing
declaration leaves it not confirmed.

Two findings of the same "could not check" kind stay blockers. ``verification
setup:`` asks the agent to install the project's declared dependencies, which it
is allowed to do, so that the compile and build checks behind it can run; one
still open when Phase 3 ends, or when an error stops the run after Phase 3 began, is
rewritten once as ``validation unverified: <check>
did not run completely (its project dependencies were not installed)``, so the
trace, the recipe, the counts, telemetry and the report all read it as not
confirmed, and the run reports its frontend as never built (below). A
diagram that failed to convert carries ``validation unverified:`` but is a known
loss (part of the project never reached the generator), so it still marks the run
incomplete.

A run whose only findings are not confirmed starts no fix attempt. The agent's
``validate_app`` lists them, answers ``verified: false`` with ``blocker_count:
0``, and tells it not to edit working code for them. On a fix run, the user's
report can corroborate what the running app did: a ``create``, ``action`` or
``runtime unverified:`` refusal that names what the user reported failing
(``finding_matches_target``) is promoted to the reported failure, repaired, and
keeps the run from claiming the failure fixed. What the report names is what the
message itself names (a path, a handler, a model class); an entity only the
routing call's ``reported_entity`` gave frames the run but promotes nothing. It never corroborates "no
conclusion about the code" or "the check did not run": ``requirement
unverified:``, ``validation unverified:``, ``task unverified:`` and the screen
check's findings (``screen:``, ``screen warning:``, ``screens: not run``) are never
promoted and never hold that gate (one tuple, ``_NEVER_PROMOTED`` in
``modify_run.py``). Leaving the screen check out is a policy choice: its findings
stay warnings until it is calibrated. ``screen api route:`` is a blocker of its
own and needs no promotion.

.. _spec-driven-not-verified:

Not verified
~~~~~~~~~~~~

One finding not confirmed says one check reached no conclusion. A whole class of
checks with no evidence at all on the delivered app is different: the run then
ends ``completed_unverified`` (the ``done`` event's ``unverified`` and
``unverifiedReason``), never plain ``completed`` and never ``incomplete``, which
stays reserved for a known defect. The classes are:

- *requirements*: no requirement verdict exists for the delivered tree, although
  the ledger was required: the extraction failed, the judge returned nothing, or
  the run's time or cost limit or a cancel stopped it. Since LLM calls stop
  shortly before the runtime cap, a run out of time before the judge lands here;
- *runtime*: a backend to start, and nothing started it on that tree: no probe
  boot (the probe timed out, a dependency was missing, the probe crashed) and no
  test workflow that booted it or passed. When no runtime check note already says
  why, the runtime gate records it as ``validation unverified: runtime gate:
  ...``, so a timed-out probe is listed once. Only the FastAPI backends the probe
  drives and the Django projects the Django startup check runs are started. A
  run that built another kind of server (a whole-application generator ran, or
  the target is a web app or a backend, and the workspace holds neither, as a
  Flask app)
  records the class with the reason "no check can start this kind of backend",
  and one that built another program (an ``other`` target, such as a
  command-line tool) with "no check can run this kind of program", a limit of its
  kind (``kind_limit`` in the run record, ``notCheckable`` in the ``done`` event),
  not a check switched off: no edit can give it evidence, so it never makes the
  run not verified, and its run record's ``stop_message`` says the runtime could
  not be checked. The verification report's line on the app's runtime gives that
  reason instead of "no API workflow was run", ``BESSER_GENERATION.md`` leaves out
  the "Not run" line and, for a program, the count of requirements confirmed
  through the app's API, and the progress steps do not announce a backend start;
- *records*: the probe started the backend, no entity came back created, and no
  workflow created a record and read it back ("no record could be created through
  the API"); a single refused create stays a finding not confirmed. A Django
  project that passed the Django startup check, with no FastAPI backend started,
  records the class with the reason "no check creates records in this kind of
  backend", marked like a check that is off (``configured_off``, ``records`` in
  the ``done`` event's ``checksOff``): no edit can give it evidence, so it never
  makes the run not verified;
- *build*: a frontend with a ``package.json`` that was never built (its
  dependencies were not installed, or a limit stopped it).

A run in which no API workflow ran is not one of these classes: the startup
check may still have booted the app and created records. Such a run can end
``completed``, its run record's ``workflows_run`` is 0, and
``BESSER_GENERATION.md`` says "Not run: no test workflow ran against the app, so
no requirement was confirmed by running it".

A class the server has switched off (the requirements ledger, the startup check,
the build check or shell tools) has no evidence on any run there. It is reported
apart, as ``configured_off`` in the run record and in the ``done`` event's
``checksOff``, and never makes a run "not verified". When the judge did not run on
the delivered tree (including when it was deferred until the app starts and
saves data), the recipe keeps the last verdicts as ``unverified`` with the
note "not judged on the delivered version of the app", so the report never says a
requirement was found in code nobody judged. When no judgment of the run completed,
the recipe records each requirement the judge would have been asked about as
``unverified`` with the note "not judged: <why>" (a deferred judge: "not judged: the
app must start and save data first") and ``never_judged: true`` (and no
``last_judged_in_run``), so the report and the next edit keep the list. In a modify
run, a requirement carried from the previous run keeps that run's verdict as it was
(an implemented one with its citation): this run has nothing to replace it with. When
this run changed the files that verdict rests on, it is marked
``kept_from_previous_run`` and the report lists it as not confirmed ("not checked on
this version"), never as found in the delivered code. A requirement no judge
answered in this run either keeps ``never_judged``.

One Python defect is one finding: a file that does not parse is reported as
``Syntax error in``, without the python contract's and ``ruff``'s copies of the
same parse failure, and an undefined name the python contract reports (it also
judges names behind ``from x import *``, where ``ruff`` cannot) drops ``ruff``'s
``F821`` for the same name and line. A name used many times in one file is one
finding, at its first use, ending ``(+N more uses)``: ``ruff`` ``F821`` /
``F811``, the python contract's undefined names and ``tsc``'s ``TS2304``. One
forgotten import in a 40-endpoint router is two blockers, not 105.

A finding's message is written for the agent. Where the user reads about it (the
run card, ``BESSER_GENERATION.md``, an incomplete notice) it is said in one
sentence that ``validation/user_wording.py`` builds from the same prefix, for
example ``Creating order (POST /order/) could not be tested automatically: it
needs an existing Customer first.``. A new prefix gets its sentence there;
without one it reads as a generic sentence.

Only ``blocker`` findings spend LLM turns. The recipe's ``run.counts.blockers``
counts the blockers still standing when the run ended and
``run.counts.not_confirmed`` the findings not confirmed; the ``done`` event
carries ``notConfirmedCount`` and, for released editors, a ``blockerCount`` that
on a run that is not incomplete adds the two (see :doc:`api`). The
``verification`` report reads the same split: a finding not confirmed is listed
under ``notVerified``, a blocker never is. A plain warning, which is neither (an
endpoint-coherence or form-field-type finding, a screen warning, an acceptance
cell, a lint finding), is listed under ``advisory``, "Seen, not blocking" in
``BESSER_GENERATION.md`` with its count: it withholds nothing and is not counted as
not confirmed. The screen check's notes on what it could not look at (``screen
warning: ... not checked:`` and ``screens: not run``) and the note that the
requirements judgment was deferred are listed under ``notVerified`` instead, and a
finding not confirmed is never listed under ``advisory`` as well.

.. _spec-driven-design-fidelity:

Design fidelity
---------------

When the GUI model carries a stylesheet, the React generator writes it to
``src/design.css`` and renders every designed screen from it. To keep the agent from discarding that
design, Phase 2's system prompt gains a short section, built from the project's own ``design.css``: its ``--ds-*`` variables
and its classes grouped by role (layout, navigation, cards, forms, buttons,
tables, status, text), then the rules — never edit ``design.css`` (new rules go
in ``src/design-overrides.css``, imported after it); edit designed pages in
place with ``modify_file`` / ``replace_file_lines``, never ``write_file`` over
one; keep each page's nav, layout wrappers and generated components
(``TableBlock``, ``MethodButton``, ``CrudButton``, ``FormBlock``, charts,
metric cards); build new markup from the design classes rather than bare tags,
``style={{...}}`` objects or hex colours; plus brief design-quality guidance.
The general styling advice it would contradict is switched off for such runs:
the "loose hint" framing of the GUI model, Rule 2's ``write_file`` fallback for
pages, and the "define concrete CSS" / "one shared stylesheet" bullets. Without
``design.css`` the section falls back to the GUI model's stylesheet, embedded in
the prompt; with neither, the prompt is unchanged.

The bounded auto-fix loop
-------------------------

Blocker-level findings drive a repair/recheck loop within the remaining turn,
cost and runtime budgets. Only blockers reach it: a finding that only says a
check could not run (a warning) starts no fix attempt, and the step shown for
an attempt ("Fix attempt 1: fixing 2 of 3 blockers ...") counts those apart.

Each attempt has targets. Its prompt lists the blockers, each with the
workspace files and lines it names, and while it runs the write tools
(``write_file``, ``modify_file``, ``replace_file_lines``, ``delete_file``)
accept the files the blockers name, the files those import or that import them
(relative imports, and ``paths`` aliases from the frontend's tsconfig), the
other source files of their folder, and new files. A frontend file also brings
the app's entry and routing files, and a ``missing module:`` blocker brings the
dependency manifest (``requirements.txt`` / ``package.json``). A write elsewhere
is refused with the list of allowed files; repeating the call with
``needed_for`` naming the blocker it is needed for writes the file, and the
trace records each widening as an ``edit_scope`` event. A blocker that names no
file (a failing route, a missing requirement) leaves that attempt free to edit
any file. The scope is a guide, not a guarantee: any stated reason widens it,
and shell commands are not scoped. Because the other source files of a named
file's folder are in scope, an attempt that fixes the named defect and also
edits, say, other routers is kept unless those edits change a finding. The
scope reduces drift; it does not prevent it. Keeping or reverting each attempt
is what protects the tree.

An attempt is never kept when the runtime probe, which measured the tree before
it, no longer finds one of the entities it measured there on a backend that
still starts (compared by entity name, so a create the probe already maps onto
its table counts as the same entity). Removing a crashing create route, or
moving its body off the schema the probe reads, makes that create absent, not
fixed. The same holds for a create the probe can no longer read, for example
one whose request body was renamed or whose handler now writes a table the
probe does not map, even when the restructure was meant. Otherwise an attempt
that edited the tree is kept only if all of these hold:

1. It retired at least one blocker it faced, or a runtime blocker it faced now
   fails with another error. Attempts compare requirements by
   id and status rank, since a re-judge rewords its note: a requirement is
   retired when its status rises (missing to partial is progress, though it
   still blocks), or when it no longer has a blocker and the judge ran on the
   tree after the attempt. A requirement that disappears because the judge was
   deferred, failed or was stopped, or the requirements could not be extracted,
   is not retired. Neither is a crash (``create contract:``, ``action call:``,
   ``read contract:``) at a route that now refuses the probe with 401/403, or
   that needs a record the app no longer lets it create, unless a ``test_api``
   workflow shows the route working: put behind a login, it is hidden, not
   shown fixed. The next attempt is asked for that workflow. Missing and unsupported rank
   the same, so turning one into the other is neither progress nor a fall.
   A runtime finding (``create contract:``, ``action call:``, ``read contract:``,
   ``create unverified:``, ``action unverified:``) is compared by what it tests: its
   kind, backend and route. The same route failing with another message is
   neither retired nor added; the next attempt's prompt says it is still
   failing and quotes the new error. The probe's generated input quoted in the
   message is not part of the comparison, nor is a memory address
   (``0x7f...``) an exception text prints, new in every process. Other
   findings are compared by their message with line and column numbers
   ignored, since an edit moves the errors it leaves; any other number
   (``/e2/`` against ``/e3/``) tells them apart.
2. Every observed failure it added (a check that watched something fail, not a
   judgment or an unknown) belongs to a check family that could not run on the
   tree before it. Fixing the front failure of a layer shows what it hid: a
   missing module or a startup failure hides the runtime checks (where the
   probe measured that tree, its boot verdict decides instead), an entity the
   probe could not create hides its own action calls, the reads of its record and
   the creates that need its record (the probe's records of both trees name the entity of each route;
   without them nothing is excused), a judge that was deferred, failed or
   stopped hides its verdicts, and so does a requirement extraction that failed
   (it is retried once, on a later round), missing
   dependencies or a check that did not run hide ``tsc`` and the frontend build
   of that project, and each other compiler the same way (one that read the code and
   lacked only the project's packages hides nothing: a new syntax error is new), ``tsc`` errors hide its build, and a syntax error hides the
   lint of its file. A compiler that showed only part of a project's errors
   before the attempt hides the rest in the same way: a list cut at the
   collector's limit ("+N more errors truncated"), or, for ``tsc``, a list of
   syntax errors only (it reports type errors once every file parses). This is
   read from the tree before the attempt only, so an attempt that repairs some
   of twenty errors is kept although other errors come into view; while a list
   is cut, a file the attempt broke in that project cannot be told from them and
   is left to the next attempt. The families are one table in ``validation/issues.py``; a
   finding of no family always counts. A failing ``test_api`` workflow that the
   attempt itself wrote is in the same position: it tested nothing on the tree
   before, so it is not an added failure. It is compared by its exact name; a
   workflow that existed before the attempt and fails now does count. So does
   a new one when the attempt faced no blocker (it repaired authorization
   warnings only): such a repair must not end with a blocker.
3. The blocker count, leaving out the added findings of those hidden families
   and those new workflows, is no higher than before; a requirement whose status
   fell counts as one more. A kept attempt can therefore leave more blockers
   than it faced, when the extra ones are workflows it wrote: they are the next
   attempt's blockers, and the repair they came with is not thrown away.
4. An app that started still starts.
5. Where runtime checks ran on the tree before, no more entities fail to be
   created, and no more actions fail, leaving out those of entities the probe
   could not create before (counted from the probe's records, or from all
   findings, warnings included, where the probe did not measure the tree). A
   create the app refuses the probe with 401/403, or that needs such a record,
   does not count when a ``test_api`` workflow created and read back a record
   through it on that tree, as with a route only staff may use, or, for the
   account's own entity (the register route creates it, and it has a column the
   login asks for), signed up and logged in. The refusal
   alone excuses nothing: it looks the same when nobody can use the route.

A known limit: the count in condition 3 does not weigh findings, so an attempt
that fixes some observed failures while as many requirements go from
implemented to missing is kept at an equal count.

An attempt that is not kept is rolled back to the tree from before it, which is
checked again; the findings only the discarded tree showed are listed in a
``validation:`` note, the tool calls it made are marked ``rolled_back`` in the
run record, and checklist items it had verified are reopened. The ``test_api``
workflows it added, changed or retired are put back as they were, and the note
names them: they test behaviour the restored code never had. When the attempt
had retired a blocker, changed a runtime blocker's error, or left it unshown
behind a refusal, one more attempt
starts from the restored tree, its prompt naming why the previous one was
rolled back; the loop ends if that attempt is rolled back too. Once an attempt
is kept the loop continues as usual, and a later rollback may be retried again.
The note of the rolled-back attempt stays in the findings, and the run reports
a rollback only while the restored tree is the one that ships. An attempt that
moved nothing forward ends the loop when it is rolled back. The tree that ships
is always the last one kept, so a retry can cost one more attempt but never
stacks a regression on the shipped tree.
An attempt that edits nothing is checked again when it moved evidence (a
checklist item, a corrected scenario, an accepted citation) or dependencies (a
successful ``run_command``, or a change in a
project's installed ``node_modules``). It continues the loop only if that check
meets the same five conditions; having no edit to undo, it otherwise ends the
loop. An attempt whose every write was refused gets one more attempt, with the
refusals in the next prompt. A blocker set seen before ends the loop too. Unresolved output remains explicitly incomplete. Startup and
data-entry failures are repaired before spending tokens on business requirement
judgment.

A fix turn whose reply is cut off at the output-token limit is retried with
an instruction to emit less, up to four times per attempt, rather than
applying a half-written edit.

No tool is forced in a fix attempt, as in Phase 2: it ends when the model ends its turn or
it has made 40 tool calls, and an attempt without a successful edit is logged as
``ended with no successful edit``. Phase 3 tool calls are recorded in the trace
and the recipe exactly like Phase 2's.

Evidence-only findings and generated API assertions do not force a source edit.
The agent can inspect saved scenarios, correct a mistaken expectation with a
specification-grounded reason, or cite an already-present implementation.
A correction that leaves out requests which passed in the scenario's last run
gets them back at the end of the corrected scenario, their ``{{N...}}``
references renumbered, and the result's ``restored_checks`` names them once the
scenario ran. Resending the same corrected list later reruns that scenario, the
restored requests included, with no new reason. It is refused, as before, when
such a request reads a response it would no longer have, when the scenario would
exceed 20 requests, when the app did not boot (the restored requests did not run),
or when a restored request fails at the end (it ran after the corrected requests
changed the data): the saved scenario is then kept unchanged and the result
carries the report. A resumed run keeps the corrected list it was sent as.
Accepted scenario/checklist corrections count as progress; changing a judge's
opinion alone does not. Cancellation is checked between repair and validation,
so stopping a run does not trigger another paid coverage judgment.

Repair prompts retain the original specification, current files/symbols, actual
action handlers and recent rejected operations. Each attempt is a new
conversation, so its prompt also lists the files the run has edited and, after a
kept attempt, what that attempt edited, which blockers it retired and which are
still failing with another error. Its prompt also carries the current text of
the files its blockers name, in repair order, as ``read_file`` returns it (with
a ``read_id`` for ``replace_file_lines``), up to 24,000 characters in all; a
file that does not fit gets the excerpt around its line instead, and an
identical ``read_file`` of a shown file in that attempt returns a short
"unchanged" note. A requirement blocker names no file in its text: the files
its verdict cites or asked to read are shown in the same way, and they do not
limit what the attempt may edit, because a missing behaviour is often repaired
in a file the judge did not look at. An attempt whose blockers are all unverified evidence gets no
file text. A repair sends the tools and the system prompt of the Phase 2 loop
unchanged, so the provider can serve them from its prompt cache. Its message then
says to act only on the blockers listed, names the files deleted since that prompt,
and carries the size and symbols of the files that prompt lists by name only and of
those new or changed since, the blockers, the excerpts and whatever
that prompt lacks (the inspection handoff, for example). If the cache has expired
before the repair (slow checks after the loop, for example), the repair stores that
longer prompt again and costs more than with one of its own: about 16,000
instead of 1,000 characters of system prompt in a small scripted app (sizes only,
nothing was paid). Where the cache cannot help (a resumed repair, another model or
tool list than Phase 2's, a model whose cached input costs no less) or that prompt takes over half of a known context window, the parts that are fixed for the
run (the original specification, the inspection handoff, the domain model and the
requirements ledger) form a shorter system prompt of the repair's own, identical in
every round, and the message lists all current files. The action handlers and the relationship
mutation coverage are sent only when a blocker concerns behaviour, not for a round
whose blockers are all syntax, import, lint, compiler or dependency errors. The
prompt lists at most 30 blockers in repair order, counts the rest by kind, cuts a
message over 1,200 characters with a marker, and names a requirement already in
the ledger by its id. Validation still records and reports every blocker.
A ``requirement unverified`` verdict is not confirmed, not a blocker, so it is
never sent to repair and no fix attempt is spent on a citation; a
``requirement unsupported`` one is a blocker and is repaired.
``validate_app`` lists the requirement blockers and the requirements not confirmed
of the last judgment too (no new judge call), so the fix agent is never told the
app is verified while the run holds one; an unverified requirement's message tells
it to implement behaviour only if it is really absent, since citations are
re-judged automatically. When the
judge found the requirement implemented and one of its citations is a fragment found
in exactly one line, the message names that line instead and tells the agent to cite
it: ``validate_app`` takes ``citations=[{requirement, path, line}]``, and accepts only
that whole line (the judge's own citation, completed, never a line the agent picks),
checked exactly like the judge's citations against the source of the current
judgment. A verified one replaces the judge's citation in that judgment, its note
says the fix agent supplied it, and the trace records a ``requirement_cited`` event;
it holds until the cited files change. Any other citation, a requirement the judge
left unverified, partial or missing, source edited since the judgment, or a
malformed item is refused, one reason per citation. A
judgment of other source than the judge would read now (an edit to a judged file)
is listed as advisory, "judged before your latest edits; it is re-judged when you
finish", and does not count as a blocker there; an edit to a file the judge does
not read (a README) changes nothing.
Excerpts use the file/line formats emitted by the checks. Unchanged source is not
counted as repair progress merely because a judge's blocker count changed.

Requirement judgments are cached by source/configuration revision. After an
edit, a verified requirement keeps its verdict without being judged again only
while every file its citation names, and every file those rest on, is
byte-identical to the version it was verified against (a verdict with no
recorded file hashes is judged again). A cited file rests on its direct local
imports (a stylesheet is not one) and on the files that import it and are
imported by no judged file, such as the ``main.py`` that includes a cited
router, with what those load by name (the generated backend's ``extensions.py``,
through ``import_module``); one level only. An edit to any of these re-judges it, even when the
cited line survives. An edit further away does not: when the cited router is
included by a module that ``main.py`` imports, neither that module nor
``main.py`` is among them, so a change there that stops the cited code from
running keeps the verdict. A single bounded citation-repair
judgment per revision, right after the judgment or on a later pass, may revisit
only unverified entries without a code change.

A gap that two rounds of one judgment showed stays a blocker on that source, also
after a round that says less (unverified, no counterexample, an "implemented"
whose citation does not verify): only a verified "implemented" takes it back.
After any edit the next judgment decides alone, so a gap repaired in a file the
judge did not name does not come back.

Evidence must name a real application source file and quote an
executable line; traces, recipes and unrelated files cannot validate a claim.
Failure to extract requirements remains unknown and blocks verified completion.

.. _spec-driven-modify-requirements:

A modify run is answerable for its own request and for what it breaks, not for
the whole application again. When the seeded recipe records requirement
verdicts, the run keeps the previous run's requirements (same ``R`` numbers, at
most 128) and extracts only the user messages the previous run's request did not
hold: the later messages after those the conversation shares, from its start,
with the previous run's (a message sent to a run that was cancelled counts as
new; a retry the conversation did not keep does not make the messages before it
new), with the earlier conversation and the numbered requirements as context, so
"retry", "yes" or "the same for the other screen" resolve. When the new messages
are empty or are only the previous run's newest message (the same request sent
again, also the request as it was before a retry the conversation did not keep),
the run continues earlier work without that call. Any other message is
extracted, also one that repeats an older message of the previous run (a change
asked for, reversed and asked for again). Their requirements follow the previous ones.
The extraction also names the previous requirements a new message changes, asks
for again or removes. Those stay in the ledger and are judged as usual (an
extraction that names every requirement cannot empty it): met, they are met;
unmet, they are a warning, ``requirement changed by your newest message:``, never
a regression and never work for the fix loop; when it was implemented as the
previous run ended, the warning says so, which tells a deliberate change from a
break. A changed or restated requirement comes back as a new requirement of its own.
A previous requirement whose text names what the run's model change removed or
renamed is treated the same way (see :ref:`spec-driven-modify-mode`). The planner,
Phase 2 and the fix attempts see such a requirement, in this run and every later
one, marked as changed by a newer request or model change, so its old form is no
work.
It also says whether the messages only ask to retry, continue or finish earlier
work. When that extraction fails, the whole request is extracted instead and
judged as in a run without a previous ledger. When the editor sends its own
requirements, a previous verdict is kept for
the requirement with the same trace id, else the same text.

The previous verdicts are taken as of the tree the run starts from: an
"implemented" citation is checked again against it (one that no longer matches
stays "implemented" but is judged again), and every verdict records the hashes of
the files it cites or names and of the files they rest on; a verdict that names no
file records none and is judged again. A verdict whose files this run leaves
byte-identical is not judged again, whether it was met or not. When the judge is
asked about the others, its ``llm_call`` trace record lists under ``carried`` the
ids whose earlier verdict (the previous run's, or an earlier check of this run)
stood this way. A recipe whose
verdicts cannot be read is ignored, and the whole request is judged. Then:

- a requirement that was implemented and is no longer is a blocker, and its
  note says it was implemented when the previous run ended;
- a requirement of the new messages that is not implemented is a blocker;
- a requirement the previous run had left partial, missing or unverified that
  is still so is a warning, ``requirement still open from the previous run:``.
  One the previous run never judged (``never_judged``) was not known to be unmet:
  judged missing or partial with a named file (an inspection path or a citation)
  that this run changed, or a file that one rests on, it is a blocker, since this
  run may have broken it; otherwise it is a warning, ``requirement the previous run
  did not judge, not tied to a file this edit changed:``. A missing verdict
  rarely names a file, so a requirement this run broke without the judge naming
  where is reported by that warning.
  It does not drive the fix loop and does not make the run incomplete; the
  report lists it with "open since the previous run". When the new messages only
  ask to retry or finish earlier work, these requirements are this run's own
  instead: judged, and blockers while unmet. The incomplete-extraction gate and
  the requirements derived from the model or the agent are never carried this way.
- a requirement the messages of an earlier run changed, restated or removed (it
  has ``retired_in_run``) stays retired in every later run: unmet, it is a warning,
  ``requirement changed by an earlier message:``, never open from the previous
  run and never a blocker, also when the new messages ask to finish earlier work.
  A retired requirement, met or not, is left out of the verification report and
  its counts, with its warning: the request retired it, and the requirement in its
  new form, if any, is judged and reported on its own.

The same verdicts scope what a modify run plans. A carried requirement the previous run
delivered (its verdict "implemented", its cited files and the files they rest on unchanged
when planning starts, and no message, of this run or an earlier one, changing it) is shown
to the planner and to the Phase 2 prompt after the others, as delivered work to keep, with
no task planned for it. The new messages' requirements, and the carried ones left partial,
missing or unverified, changed or retired by a message, whose citation no longer matches the
tree, or whose files changed (by the regeneration, for one), are planned as work. The whole
ledger is planned when the base recorded no verdicts, when its verdicts were not given on the
tree the run starts from (a cancelled edit's ledger, a repository with commits since its
run), and when the model changed since the previous run. All of them are still judged as
above. The ``gap_analysis`` call of the run log records the ids handed over as delivered
(``delivered_requirements``).

The judge gives a ``partial`` or ``missing`` verdict a ``counterexample``
(``operation``: a route or a file; ``outcome``: the result it gives instead, or what it
lacks; ``expected``: the result the requirement demands there, which the tool schema
leaves optional and the prompt asks for with every counterexample, since a focused
round's ``missing`` that settles a ``partial`` is checked as one). A ``partial`` is kept only when its
``expected`` and ``outcome`` are two different results (compared ignoring case, spacing
and a closing full stop): an outcome that restates the required result, or a
counterexample with no expected result, shows no failing case. A
``partial`` whose counterexample names a route is kept only when the app declares that
route (a Python route, matched as the API check below does; in an app with none, a named
route is taken as it is) or a frontend file calls it with that method (a call to a route
nobody serves is the gap itself); one that names no route is kept when it names a file
the app has. Any other is recorded as ``unverified`` with ``gap_not_shown``, a
``requirement unverified:`` finding that is not confirmed. A verdict recorded before
the field existed has none, so a stored ``partial`` replays as ``unverified``. The
report lists an unmet requirement with its counterexample (an older verdict with its
note).

The judge tool lists each verdict's ``status`` last, after the ``evidence`` (its
citations), the note and the counterexample, so the model writes its conclusion after
its reasoning, and bounds the ``outcome`` to one observed result (300 characters). The
prompt names these fields as the tool does. A judgment that answers ``implemented`` for
two or more requirements and quotes no source line for any of them (a citation with a
path and no line counts as none, as the check reads it) is a malformed reply: it gets the judge's
one retry, on the primary model. When the retry returns nothing usable the first reply
stands; either way the judgment kept is checked like any other, and an uncited
``implemented`` is never verified. A
verdict field the tool does not have is not read, and is named in a warning in the
log. A ``partial`` that would block
is one judgment: the focused re-judge, shown the gap it claims (``claimed_gap`` in its
feedback), checks it once more on the same source, and the blocker stands only when the
two agree (a second ``partial`` that shows a gap, or a ``missing``). A cited
``implemented`` that verifies replaces it; an ``unverified`` or uncited answer leaves a
``requirement unverified:`` finding. When the call cannot be made (stop, budget, judge
failures), the first verdict stands. A fix attempt that faces only requirement
blockers and tries no edit does not end the loop on the cached verdicts (one whose
edits were all refused is retried, told why, as before): those
requirements are judged again once per source revision, with what the attempt did and
observed (``fix_attempt``: its tool calls, the files it read, and each API scenario it
ran with the status the app answered per request), and the re-check reads the new
verdicts.

Each verdict in the recipe's ``requirements`` has a ``status``: ``implemented``,
``partial``, ``missing``, ``unverified`` (the judge could not confirm it),
``not_provable`` (see below) or ``out_of_scope``. A non-implemented verdict may carry
the judge's ``counterexample`` (above).
``open_since_previous_run``, ``not_judged_by_previous_run`` and
``changed_by_newer_message`` mark an unmet one as described above
(``changed_by_earlier_message`` too for one retired earlier), and
``verification`` says what checked an implemented one (below). Its life cycle,
by run id: ``introduced_in_run`` (the run that first recorded it in this ledger;
``null`` when that run's recipe predates the field), ``last_judged_in_run`` (the
run whose judge gave the verdict: a verdict kept because its files did not change
keeps its run) and ``retired_in_run`` (the run whose messages changed, restated or
removed it; absent while it stands).

Known limit: the files a verdict rests on are the files it cites, their local
imports and the entry files that mount them. A frontend screen that reaches the
backend only over HTTP does not rest on the backend's files, so an edit to the
backend route it calls keeps the screen's verdict.

When the editor sends the modeling assistant's requirements (the request's
``requirements`` field, see :doc:`api`), the ledger is built from them instead of
extracted. Only the kinds that can be judged from code are judged (``uniqueness``,
``validation``, ``rule``, ``computed``, ``transition``, ``action``, ``ui``,
``integration``); ``data``, ``quality`` and ``technical`` requirements are not.
Each verdict keeps the requirement's trace id as ``ref``, and the recipe's
``requirements_source`` says where the ledger came from (``editor`` or
``extracted``, or ``extraction returned nothing`` when a request that says
something came back with no requirement twice: the extraction is asked once more
after an empty answer). A request that only names the app ("an app for my library")
states none: the extraction says so itself (``names_only_the_app``), its first answer
is final and the source is ``the request states none``. In both cases the recipe's
``class_operations`` says, for each class that is not abstract, whether create, list,
change and delete ``ran`` against the delivered app (the startup check, a ``test_api``
workflow), have a route in its Python code (``in_code``) or have none (``absent``), and
the end-of-run report shows it as checked against the class diagram. It takes no model
call, is never judged, planned or repaired, and is left out for a request with a
requirement of its own ("only a list of books") and for an app with no route it can read.
A reply with no usable requirement list is asked once more
too, before Phase 2 plans; a list sent as a JSON string is read as the list. An
extracted item whose text has no word character (``...``, ``…``) is not a
requirement: it is dropped with a warning, and since it stands for items the reply
left out, that reply is asked once more too; a second reply with one is kept
without it. A modify run's follow-up extraction drops it the same way, and its
first such reply falls back to extracting the whole request. The assistant extracts from the user's first request only, so a
request carrying later messages is extracted as before, with a warning in the log.
A newest message that only asks to retry, continue or fix earlier work ("try
again", "fix it"; a bare "continue" sends the earlier request unchanged) does not
count when the request says so (``followup_states_nothing_new``, set from the
assistant's verdict): the editor's requirements and their trace ids are used, with
no extraction call, and on a modify run the message counts as asking to finish
earlier work, so the previous run's open requirements are judged and repaired.
Without that field, such a message is extracted like any other
later message: one call, and verdicts without trace ids.

The judge reads a digest of the app of at most 200,000 characters. The schema files and every
file somebody wrote or changed are shown whole. A generated file nobody touched is shown as its
*contract*. Of a Python file that is the code without imports and docstrings, in which a decorated
function (a route, a hook) is cut to its header, the functions inside it, and where it raises or returns
early, with the conditions around that. Code from the model's own methods stays whole. Of a script it is the
lines with links and routes, and only its name when it has none; a generated page is shown whole. The lines
of a contract can be cited, and a verdict that names such a file is judged once more with the file
shown whole; what the judge then finds missing or partial counts as in a first judgment. A file counts
as untouched when it equals the stored generator output, or when the line attribution
(``.besser_attribution.json``) records that nothing was added or removed since the generator wrote it. An
app without those records, or one that came with them from outside, is shown whole.

After a repair, the next check of the same run leaves out the untouched generated files that no open
verdict names, except those that declare routes, and lists them by folder. When a requirement to judge has
no verdict yet, it gets the whole digest again. A focused re-judge (below) that would ask the same question
about the same code as an earlier one in the run is not sent: that answer stands.

On a model whose
served context window is known (the self-hosted qwen3 at 60,000 tokens and qwen4 at
100,000, for example; the smaller of the primary and planning models' windows), the digest is
also sized to what the window leaves once the judge's instructions, the original
request, the previous round's feedback, the requirement list and the reply (250
tokens per requirement, at least 4,096) are counted, and the request goes through
the same pre-send fit as every other call. The original request is never cut: a
request whose fixed part alone overflows the window is not sent, and the judge
counts as having returned nothing. The same holds when the fixed part fits but
leaves no room for a single source file (the first judge or the focused re-judge):
a judge shown no code would report correct code missing. Which files fit is decided by rank: the schema files first, then the backend code ranked by
the share of its lines the agent wrote (a module the generator never wrote
first, untouched generator output last), with 30% reserved for pages and
components. The shares are read against the stored generator output, which a
FastAPI backend and a web app's backend and typed client have; without one,
routers come first. The files that fit are shown in an order no edit changes
(cited files, schemas, routers, other Python, pages and components, the rest,
each by path; contracts stand in the same order), after the original request and before the previous round's
feedback and the requirements, so on a provider that caches any repeated prefix
(OpenAI-compatible endpoints, vLLM, Ollama) a repeated judge call can reuse the
prompt up to the first file that changed. Anthropic caches only up to a marked
block: the judge's tool and instructions, the same in every judge and re-judge
call, are marked; the prompt is not, since no later call sends it again and
writing it costs a quarter more than sending it. When the whole app does not
fit, a generator file the agent edited in under half of its lines is shown as
its edits with three lines of context; the unchanged generator lines left out,
and the places where generator lines were removed, are marked. A file over 1,500
lines is not compared (its share is unknown) and is shown whole. Files cut, left
out or shown as edits are listed; a partial, missing or unverified verdict naming
one is judged once more with that file shown whole. After the files a verdict names,
the round is shown the files it is about by the app's structure: the tests when the
verdict cites nothing or names a test, a server-rendered app's templates and static
files, and the files that declare routes (mounted routers, a router of pages, URL
patterns). Tests and HTML templates are shown only there: neither is judged source, so
neither is citable. A focused call shows up to
ten distinct files, the files each requirement names first, taken from each in turn,
so one requirement's files cannot crowd out another's. When a round's requirements
name more files than one call shows, the round is split into up to three calls, each
requirement joining the first call its own files fit in; the requirements no call has
room for join the last one. Each call is a ``requirements_rejudge`` trace event and
counts in the run's usage like any other. That focused answer replaces the
verdict only when it is a verified "implemented"; otherwise a missing or partial
from it proves no absence, so the checked verdict keeps its status (but an
``unverified`` answer, or an ``implemented`` one without a citation, turns a
``partial`` into ``unverified``, and a ``partial`` whose counterexample shows the gap
settles one whose first answer showed none), and it takes
the focused judge's citation (when it gave one), note and inspection paths, which
name the files that judge saw. There are two exceptions: a refuted citation (``requirement
unsupported:``), whose file that round shows whole, and an ``unverified`` verdict that asked for
a generated file shown only as a contract, or left out of a later check, and now got it whole. A
missing or partial answer then becomes the requirement's status, a ``requirement:`` or
``requirement partial:`` blocker. An answer naming a file that round left out gets
one more round with that file shown, together with every other file the answer
names (its citations, inspection paths and the files its note names), including
those the round showed for another requirement. An inspection path may be a glob
(``src/**/*.css``); the files globs match fill only the slots the named files leave.
An empty citation fails as "no source line is cited", never as a citation of code
that exists nowhere.

Stylesheets (``.css``, ``.scss``, ``.sass``, ``.less``) are judged source: a
stylesheet rule is a citation like any other line, and a rule inside a comment is
not. The whole-app digest shows them, last, only when a requirement is about
appearance (its text names a colour, font, hover, cursor, border, shadow, accent,
spacing, layout, styling and the like); otherwise they are listed as omitted, so a
verdict naming one is judged once more with it shown. In a stylesheet a line
starting with ``#`` is an id selector and is kept. A stylesheet a cited page imports
is not among the files the verdict rests on, so a style edit does not re-judge it.

Two kinds of requirement cannot be shown by citing a line of code, and the
extraction labels them: ``absence``, something the app must not have at all ("no
data export", or data invented beyond a given source such as an imported file;
never a refusal the app enforces), and ``preservation``, existing behaviour a
change must keep working as it is. Neither needs an enforcing line: a citation
of where the data comes from can verify an absence. When the judge leaves one
unverified, it is settled without a citation, never as met, and an unverified
absence is not sent to the focused round:

- An absence is ``not_provable``, with a note that it cannot be shown by citing
  code. The app's files are not scanned for it: a find could not tell the excluded
  feature from a requested one, and finding nothing proves nothing. Only the
  judge's own missing or partial verdict blocks an absence.
- A preservation is ``not_provable``. Its note names the files the judge named for
  it (inspection paths and citations), and the files they import or are mounted by,
  that changed since the previous version (in a modify run the files as the run found
  them, before its model sync and regeneration; otherwise the stored generator
  output), or says that none did, which does not show the behaviour still works.

A ``not_provable`` requirement is a warning, ``requirement not provable:``, never a
blocker; the report lists it as not verified, with its note. A judge verdict of
missing, or partial with a counterexample, for either kind stays a blocker.

A ``partial`` verdict is a blocker only with a counterexample that shows the gap
(the ``counterexample`` of its verdict, above, asked for in the first judgment and the
focused round alike). Its prompt says that stylistic or implementation-detail
objections, files it was not shown and "cannot be sure" are not partial. Besides naming
a route or a file of the app, the counterexample must state the expected result and an
``outcome`` that is a different one, and the outcome must state what happens: one that
only may happen ("may", "might", "possibly", "cannot be sure") shows no gap.
Then:

- With such a counterexample, the finding is ``requirement partial:``, a blocker as
  before; the counterexample is in its text (after ``— counterexample:``), so the
  Phase 3 fix prompt names the case to make pass, and the report lists it as shipped
  unenforced with the counterexample.
- Without one, the verdict is recorded as ``unverified`` with ``gap_not_shown`` and the
  finding is ``requirement unverified:`` with ``judged partial, but the gap is not
  shown``: not confirmed, counted in ``notConfirmedCount``, never a blocker and never
  repaired; the report lists it as not verified.
- A ``missing`` verdict blocks as before, with or without a counterexample.

When the focused round keeps a partial on its own note, the partial carries the
focused judge's counterexample, or none. Counterexamples are not run against the app.

Every extracted item also carries a required ``subject``, who it asks to act:
``app`` (something the application must do or have), ``existing`` (behaviour the
application already has that must keep working as it is) or ``builder`` (how the
builder should work, test, verify or report). The ``kind`` is optional, and live
extractions leave it empty, so an item without a kind takes its class from the
subject: ``existing`` is a ``preservation``, ``builder`` an ``instruction``, and
``app`` leaves the kind empty. A kind the extraction gave wins over the subject.
An ``instruction`` the extraction gave, by its kind or its subject, passes the same
check in code as the judge's ``instruction`` answer (below); where the check refuses
it, the item has no kind and is judged as a requirement, with a warning in the log.

The extraction may label a sentence that tells the builder how to work, test or
report ("verify the behavior by exercising the API", "test it", "explain what you
did") ``instruction``. Such an item stays in the ledger for traceability, is never
sent to the judge (its verdict is ``out_of_scope`` with a note saying so) and gives
no finding and no line of the verification report. A sentence about what the app
itself must do ("read the values from the database") is a requirement, not an
instruction.

An item the extraction left without a class (no kind, and a ``subject`` of ``app`` or
none, as in a record from before the field) may still be one, so the judge may answer
``instruction`` too, in the first judgment and the focused round; its prompt gives the recorded
process sentences as examples and "read values from the database" and "preserve the
existing CRUD API" as requirements to judge. The answer takes the same path as the
extraction's kind (the verdict's ``kind`` becomes ``instruction``), but only where a
check in code allows it: never for an item the extraction gave a behaviour kind, one
traced to the model (``ref``, a conversion issue), one naming a route, an HTTP method,
a status code or a model element, or one with no word about working or verifying
(verify, test, exercise, explain, demonstrate). Otherwise it stays ``unverified``, its
note saying why. The run record counts the items set aside (``counts.instructions``,
absent while zero), and the run report's Outcome section shows the count.

The recipe records, for each implemented requirement, ``verification`` and a
``verification_note`` giving its API half and its screens half apart. The API half
is exercised only when a ``test_api`` call that passed on the final tree, in a step that
checked its result (an ``expected_status`` or ``expected_fields``; a step that only calls
the route proves it answered), hit a route whose request runs the cited code (a modify
run's workflows of the previous version count when their replay on the delivered tree passed): its decorator, its handler (also one registered
with ``add_api_route``), or a function of the same file the handler calls or names in
``Depends(...)`` (not a parameter, variable or nested function of the handler with
that name), under the literal ``prefix=`` of its router (a router whose prefix
is not a literal verifies nothing). A call FastAPI refused before the handler ran
(its request-validation 422, a ``detail`` list of ``loc``/``msg`` errors, each ``loc``
starting with ``body``, ``query``, ``path``, ``header`` or ``cookie``) hit no handler and
exercises nothing; a refusal the handler raised, any 4xx a dependency or the handler
answered (a 422 built from its own validation errors among them), still counts. An abridged citation ("a ... b") counts a route
only when the route runs every part of it; when a part is too short to locate, the
parts left may be code several routes share, so it counts no route ("API: not run
(a part of the abridged citation is too short to tell its route)"). The note names that call ("API: a passing
workflow called GET /x/, the cited route"). A call to another route of the same file
proves nothing; a citation no route runs (a model, an import) is found in the code
whatever ran: "API: not run (no cited line is in a route handler)", and cited backend
code whose routes the check cannot read (not Python) says "API: not run (the check
cannot read the routes of the cited code)". No check renders a
screen, so a cited frontend file is never exercised, and the note says why: "screens:
not run (the frontend builds)", "(the frontend build failed)", "(the frontend build
check did not run)" or "(no frontend)". ``verified`` means every cited half was
exercised, ``api_verified`` that the API half was and screens are cited,
``unverified`` anything else. It is reported, never a blocker: the verification
report counts a ``verified`` or ``api_verified`` requirement as confirmed and an
``unverified`` one as found in the code but not run. The recipe also records
``business_rules_stated``: ``false`` only when the ledger ran and extracted no
requirement at all and the model has no rule, ``null`` when the ledger did not
run or extracted nothing from a request that says something (the end-of-run
report then says that the result was checked against the class diagram, or, without
``class_operations``, that the request's requirements could not be extracted). When it is ``false``, the repository recap and the end-of-run report say
"Your request stated no business rules, so none were enforced or checked", and
the ``AGENTS.md`` block carries it as a note outside its "Still open" list; the
next run's prompt does not get that line, from the recap or from ``AGENTS.md``.

Model conversion losses
-----------------------

An OCL rule that cannot be parsed or attached is not silently removed from the
spec-driven handoff. The converted model retains ``conversion_issues`` with
stable identifiers, diagram/element provenance, the original expression and
the conversion reason. Invalid rules stay out of executable model constraints.

The planner, customization prompt and repair prompt receive these diagnostics.
Each loss becomes a harness-owned recovery task and a requirement checked
against current application source. Closing or dropping a task cannot discharge
the corresponding requirement. If coverage verification is disabled or cannot
run, recovery remains explicitly unverified and blocks verified completion.
Successful evidence is tied to the current code revision; it does not rewrite
the user's model or prove end-to-end behavior. Diagnostics remain in the recipe
under ``model_conversion_issues`` for review even after code recovery succeeds.

The original natural-language request takes precedence when a rejected model
expression conflicts with it. Relationship names must be resolved from the
actual model and code, not guessed or automatically renamed.

A modify run treats rules broken by the user's own model change differently.
The converter records the element a rejected rule names but the model lacks
(``missing_element``, e.g. ``Person.phone``),
and every run's recipe records a fingerprint of each rule that converted
(``model.converted_rules``) next to the user's model (``model.user_model``). A
rejected rule is marked ``dropped_by_model_change`` only when the same rule
text converted in the previous run and the element it misses is in the previous
model but was removed from the new one (an attribute, association end or
class). Such a rule raises no recovery task or requirement, the agent sees it
listed as dropped (name and missing element only) with an instruction not to
re-implement it, and the verification report lists it as not enforced because
it was dropped by the model change. It stays dropped in later modify runs while
the element is still missing.

When the element was renamed instead (the class or attribute keeps its
identity under a new name), the rule is recovered as usual and its requirement
says to keep the rule and enforce it on the new name (``renamed_in_model``).
A new or edited rule, a misspelled name, an element that never existed, a rule
that already failed in the previous run, a recipe without the recorded model
or rule fingerprints, any other conversion failure, and every rule in a fresh
run are recovered as described above.

Validation is attempted within the run's runtime budget. If that budget is
already exhausted, the run records an unverified-completion blocker instead
of silently reporting an empty validation result. The *repair* half is a flag:
``LLMOrchestrator(auto_fix_issues=...)`` defaults to ``False`` for library
users — report by default, fix on request, the usual static-analyser
contract. The web deployment turns it on
(``BESSER_LLM_ENABLE_AUTO_FIX``, default ``true``), because shipping a
broken artifact as a green success is worse than spending a few more turns.

.. note::
   The heavy per-project compilers (``tsc`` / ``cargo`` / ``kotlinc``) are the
   one part of Phase 3 that is **opt-in** for the web backend
   (``BESSER_LLM_ENABLE_TOOLCHAIN_VALIDATION``) — they were the main driver of
   a duration and cost regression on non-Python stacks. Two further checks
   are on by default and can be switched off per deployment: executing the
   generated backend (the ORM import check, the isolated startup and create
   probes, and ``test_api`` replay) is gated by
   ``BESSER_LLM_ENABLE_IMPORT_SMOKE_CHECK``, and the requirement judgment by
   ``BESSER_LLM_ENABLE_REQUIREMENTS_LEDGER``. Turning either off makes the run
   report that check as ``unverified``, never as passed. Every other check
   above runs on every run. See :doc:`configuration`.

.. note::
   A check that could not run reports that it did not, rather than returning
   nothing. A collector that times out or cannot be launched emits a
   ``validation: <tool> did not run (...) - its checks were SKIPPED`` finding,
   because an empty result is otherwise identical to a clean one and the run
   would report "0 blockers" having verified nothing. These are ``warning``
   findings on purpose: not looking is not evidence of a defect.

   Every compiled language that nothing here compiles is a finding that is not
   confirmed, for example ``validation unverified: the Dart compiler did not run
   completely (the build server has no Dart toolchain; 12 file(s) were not
   compiled)``: Dart, C#, Swift, C/C++, Objective-C, GDScript and Scala
   always, and Rust, Kotlin, Java and Go when toolchain validation is off or their
   compiler could not compile them (above; the note then names the projects:
   ``the Rust compiler [api] did not run``). It counts in ``notConfirmedCount``,
   and the run gets one ``build`` gap the server sets (``nothing on this server
   compiled its Dart code``, in ``checksOff``), so a run with nothing else open
   still ends ``completed``. It keeps no checkpoint: a resume cannot install a
   compiler. An Android Kotlin module is never compiled with bare ``kotlinc``,
   which has no Android SDK; every Kotlin module left out is in one such note.

   For the same reason the acceptance matrix's ``route`` cell is *unmeasured*,
   not *missing*, on stacks its route parser does not read. That parser
   understands FastAPI decorators in ``.py`` files, so an Express, Django,
   Spring or axum backend reports no route finding at all rather than one per
   entity. The ``page`` and ``create`` cells do not depend on the backend; they are
   *not read* when the pages are in files other than scripts (above). The ``create`` cell of an abstract class is *not expected*: its
   records are created through its subclasses. So is that of an association class,
   which is created with the objects it links.
   A create whose path is read off a metadata entry the page hands down
   through components (``<EntityPage entity={ENTITIES.order} />`` passing its
   ``entity`` prop on to a form that calls ``api.post(entity.path, ...)``) is
   credited to that entry's entity. An entry of a page's metadata object that
   declares no create form (``allowCreate: false``, ``readOnly: true``), or a
   page that renders the component with ``readOnly`` or
   ``allowCreate={false}``, is not credited with one.
   Through the generated typed client, only ``<x>Api.create`` (or ``bulkCreate``)
   credits a create, to the class whose create route it posts to; a page that only
   reads another class (``projectApi.list()``) is not credited with its create. An
   import line names a module, not an entity: importing ``../api/generated/client``
   says nothing about a class named ``Client``.

.. warning::
   Validation includes isolated backend execution, not a deployment or full
   browser acceptance run. Phase 3 does not build a container, and passing
   create probes or submitted API scenarios does not prove every workflow.
   Independently exercise the generated user interface and specification.

Phase 3 is not the only place findings surface: the per-write diagnostics guard
described in :doc:`how_it_works` parses every file the moment the model writes
it, so the cheapest defects never reach Phase 3 at all.
