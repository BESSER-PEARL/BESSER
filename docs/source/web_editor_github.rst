GitHub integration
==================

How the Web Modeling Editor keeps a project, its model and its application code
in a GitHub repository. This page is for contributors: what lives where, which
rules the code keeps, and how to test it. The user-facing guide is the "GitHub
Integration" section of the `editor user guide
<https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/>`_;
the endpoint list is in :doc:`web_editor_backend`.

The pieces
----------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Where
     - What it owns
   * - ``backend/routers/github_oauth.py``
     - OAuth sign-in, the server-side session store, sign-out with token
       revocation. The browser only ever holds an opaque session id.
   * - ``backend/services/deployment/github_service.py``
     - Every GitHub REST call: listings across pages, blobs, trees, commits,
       refs, merges, pull requests, tarballs. ``push_directory_to_repo`` and
       ``commit_tree`` hold the push and merge rules below.
   * - ``backend/services/deployment/deploy_push.py``
     - The push of a deploy: which commits it starts from, and what happens
       when they are not known.
   * - ``backend/services/deployment/repo_model.py``
     - The layout of a BESSER repository, the ``BESSER-Origin`` trailer,
       credential redaction, ``ModelMerge``.
   * - ``backend/services/deployment/model_merge.py``
     - The three-way merge of ``diagrams.json`` as data.
   * - ``backend/routers/github_deploy_api.py``
     - The ``/github/*`` endpoints: save, load, create, repo summary, sync
       status, model history, pull requests, go live.
   * - ``backend/services/spec_driven/github_sync.py``
     - ``/spec-driven/import-github-run`` (a repository becomes a run) and
       ``/spec-driven/push-to-github`` (a run goes back to the repository);
       the routes are in ``backend/routers/spec_driven_router.py``.
   * - ``backend/services/reverse_engineering/``
     - Reads a repository BESSER did not create: ``code_reverse.py`` (exact,
       Python ``ast`` only, nothing is executed) and ``ai_reverse.py`` (a
       bounded, secret-free digest read by the server's model).
   * - WME ``shared/services/github/githubAuth.ts``
     - The tab's one sign-in store, read through ``shared/hooks/useGitHubAuth``.
   * - WME ``shared/services/storage/projectGitHubLink.ts``
     - The project's one link to a repository (``besser_github_link_<id>``).
   * - WME ``shared/api/github.ts``
     - Typed calls to the endpoints above, used by every feature that talks
       to GitHub.
   * - WME ``shared/components/github/``
     - The repo browser (also used by the project hub and the assistant's
       *Start from a repository*).
   * - WME ``features/github/``
     - The GitHub menu, dialogs, the chat's repository header, ``useRepoSync``
       (sync state and actions), ``useSpecDrivenGithubPush`` (pushing a run).

Repository layout
-----------------

A project is linked to one repository, and every path that writes it (the
editor's Save, the agent's push, Go live) uses the same layout, defined once in
``repo_model.py``:

- ``buml/diagrams.json``: the model, a V2 project export, and the file the
  editor reads back. The backend that writes it sets ``besserVersion`` and,
  on a stamped image, ``besserBuild`` (the commit it was built from); the
  model merge ignores both. A repository an older editor saved has no
  ``buml/diagrams.json``: its ``besser-project.json`` or the old sidebar's
  ``<dir>/<project>.json`` is read instead, found by looking for a ``.json``
  file that holds a BESSER project. When a repository holds several, the
  editor asks which one to use. The next save writes ``buml/diagrams.json``
  and removes that older file (``legacy_file_path`` on
  ``/github/project/save``).
- ``buml/domain_model.py``, ``buml/gui_model.py``, ``buml/agent_model_<agent>.py``:
  the same model as B-UML Python source, for people reading the repository.
  Always written from ``diagrams.json``, never read. Only these names are
  BESSER's: another file under ``buml/`` (a ``seed_data.py``) is the
  repository's own and is merged like any code.
- ``.besser/project.json``: which BESSER project the repository belongs to
  (``name_is_default`` is ``true`` while the project keeps the editor's
  default name, ``New_Project``), and each of its diagrams as ``{"type", "id", "title", "sha256",
  "buml_source"}``: ``sha256`` is the hash a run records in
  ``input_diagrams``, and ``buml_source`` the ``buml/`` file written from that
  diagram, or ``null``. ``buml_sources_built`` says whether the B-UML sources
  could be written; when they could not, ``buml_export_error`` names the
  error's type. A Spec-Driven Agent push adds ``run_model``: ``{"run_id",
  "source", "matches_run", "differing_diagrams"}``, where ``source`` is
  ``run_export`` (the run's own model, after a modify run changed it, written
  in the envelope the editor sent, with its trace, versions, assistant chat and
  usage only when the editor sent them) or
  ``editor_export`` (the editor's model at push time), and ``matches_run`` says
  whether that model is the one the run built from (``null`` when the run
  recorded no diagrams). For ``run_export`` that is the model the run ended
  with: the diagrams it read, with the class diagram its model sync changed.
- A push whose ``buml/diagrams.json`` differs from the repository's only in
  ``exportedAt``, ``editorVersion``, ``besserVersion`` or ``besserBuild`` leaves that file as it
  is, so a push with no other change makes no commit.
- The ``besser`` topic on the repository, which is how the repo browser lists
  BESSER projects first.
- Commits BESSER makes end with ``BESSER-Origin: editor``,
  ``BESSER-Origin: spec-driven-agent`` or, for ``besser push``,
  ``BESSER-Origin: cli``; the history uses it to tell them from a
  person's commits.
- A deploy push (``/deploy-webapp``) records its generator as a run push
  does: ``.besser_attribution.json`` and ``.agent-trace/<id>.json`` credit the
  generated lines to the generator (``web_app`` or ``agent``) and the README to
  ``besser_push``, and the record's run section is ``{"kind": "generate",
  "run_id", "generator", "options", "besser_version", "at"}``. Its commit ends
  with ``BESSER-Run: <id>`` and ``BESSER-Origin: editor``. A deploy to an
  existing repository, which keeps the repository's other files and the ``README.md``,
  ``.gitignore`` and ``.dockerignore`` files it already has, builds on the
  repository's attribution state and ``.agent-trace/`` folder: the state keeps
  the authors of the files the deploy does not write, and ``index.json`` lists
  every record. When GitHub cannot return them, the deploy still goes through
  but writes no record and no ``BESSER-Run`` trailer, leaving the repository's
  records as they were. When someone changed them since the last deploy, it
  adds only its own ``.agent-trace/<id>.json``.
- A Spec-Driven Agent download (a ZIP) carries what a hand push of it needs:
  the model the run built from (``buml/`` and ``.besser/project.json``, as a
  push writes them), ``.besser/delivery.json`` (``{"run_id", "delivered_as",
  "packaged_at", "besser_version"}``) and ``.besser/COMMIT_MSG``, a commit
  message with the run's trailers. A run seeded from the download leaves the
  last two out.
- A Spec-Driven Agent push also records how AI took part, as the
  `AI commit headers <https://github.com/dspinellis/ai-commit-headers>`_
  trailers just before ``BESSER-Origin``: ``AI-Tool``
  (``besser-spec-driven-agent/<version>``), ``AI-Model`` (the model's public
  label), ``AI-Role`` (``code-generation`` for a new app,
  ``code-transformation`` for a run that modified one) and ``AI-Tokens``
  (``input=…, cached=…, output=…, cache_write=…, api_calls=…``, the pushed run's;
  ``input`` excludes the cache reads in ``cached`` and the cache writes in
  ``cache_write``), then ``BESSER-Run`` (the
  pushed run's public id, never the run id itself; see
  :ref:`spec-driven-run-access`) and ``BESSER-Base-Run`` (the public id of the
  run it edited). A push that adds
  the Agent Trace records of several runs (runs made one after the other and
  pushed once) has one ``BESSER-Runs: <public id>`` line per added run, oldest
  first; each run's tokens and cost are in its record (see
  :ref:`spec-driven-agent-trace`). A trailer the run has no value for is
  left out. The request's text is not written, since the repository may be
  public.

Agent credentials (LLM keys, bot tokens, database passwords in the agent
diagram's config) are replaced with ``[REDACTED]`` before ``diagrams.json`` is
written, by every path including ``/github/deploy-webapp``; the editor keeps the user's local values when it reads the file back
(``shared/utils/redactedSecrets.ts``). New repositories are private unless the
user asks otherwise.

``/github/deploy-webapp`` generates the code from the same redacted diagram, so
no generated file holds a credential either. In the agent's ``config.yaml`` each
one is an environment variable, named after its place there: ``nlp.openai.api_key``
is ``${OPENAI_API_KEY}``, ``platforms.telegram.token`` ``${TELEGRAM_TOKEN}`` and the
password of the database ``shop`` ``${SQL_SHOP_DB_PASSWORD}``. ``render.yaml`` lists
them with ``sync: false``, so Render asks for the values when it creates the
service (for an existing service they are entered on its Environment page), and
its start command writes them into ``config.yaml`` there. Any other start (``python
<agent_name>.py``, ``docker-compose up --build``) reads ``config.yaml`` as it is:
write each value over its ``${NAME}`` first, and do not commit that. ``warnings`` of
the answer names the settings of each service and says this, and so does the README of
a new repository; ``config.yaml`` says it in its first lines. A credential in another place, such as the code of a tool, is
``[REDACTED]`` in the generated file, which ``warnings`` names too. An agent without
credentials is deployed with the ``config.yaml`` the user wrote.

``/spec-driven/push-to-github`` with the code of a generator replaces the keys, tokens
and passwords in its YAML files with ``[REDACTED]``, and ``warnings`` names the files.

Sign-in and the session
-----------------------

``/github/auth/login`` redirects to GitHub; the callback exchanges the code for
a token, keeps the token server-side and returns to the editor with a one-time
code in the URL fragment (``#github_code=...``). A sign-in belongs to the tab
that started it: that tab keeps a random verifier in ``sessionStorage`` and
sends its SHA-256 as ``challenge`` to ``/github/auth/login``, and
``POST /github/auth/session`` gives the session id and the account name only for
the code together with that verifier. The code lasts two minutes and works once.
The editor ignores a session found in its URL. A login without a ``challenge``
still returns the session in the fragment, for one release, for editor tabs
loaded before the update; so deploy the backend before the editor.

The editor keeps the session id in ``localStorage`` and sends it in the ``X-GitHub-Session`` header,
never in a URL, where proxy and access logs would record it (logout takes it in
its JSON body). The backend ignores a ``session_id`` query parameter: a request
carrying only that is unauthenticated. Sessions live in the
app's sign-in stores (``GitHubSessions``, built in the backend's lifespan): an
encrypted file (``USER_TOKENS_PATH``, else ``SESSION_STORE_PATH``, else the
temp directory) that outlives a restart, or memory, which does not, when the
``cryptography`` package is missing.

The editor has one sign-in store for the tab. Its states are ``checking`` (a
stored session is being verified; actions wait instead of starting a new
sign-in), ``signed-in``, ``expired`` and ``signed-out``. Any request carrying the
session header that gets a 401 dispatches ``besser:github-session-rejected``
from ``api-client.ts``, which marks the session expired everywhere at once. A
remembered username without a session also reads as expired, so a linked
project offers *Reconnect* after a reload; signing out forgets the username and
revokes the token at GitHub.

A GitHub API error reaches the editor with one mapping on every endpoint
(``_github_status_error`` in ``routers/github_deploy_api.py``): 401, 403 and
other 4xx keep their status, 422 (a name already taken, a branch that moved)
becomes 409, and a 5xx becomes 502, each with GitHub's own message. Two
exceptions: ``/spec-driven/import-github-run`` answers a missing repository
with 404 ``repo_missing``, and ``/github/gist/create`` answers 403/404 with how
to grant the ``gist`` scope.

Sync state
----------

The project's link records the commit the editor last synced
(``baseCommitSha``) and a fingerprint of the model at that commit. A fingerprint
taken right after a pull would be wrong (the editor rewrites a loaded model into
its current format), so it is taken once the editor settles
(``baselinePending``). ``useRepoSync`` compares the link with
``/github/sync-status`` (commits on the branch since the base) on menu open, on
window focus and once a minute, and derives one state: in sync, local changes,
behind, diverged, reconnect, missing. Only the newest check may set the state,
so a check answered for the commit before a save cannot show that save as a new
commit.

Writing to the repository
-------------------------

Writes never revert newer commits. Every write is a commit on top of the base it
was derived from (the editor's ``baseCommitSha``, or for an agent push the
commit the run started from, recorded in the run's
``.besser_github_source.json``):

- **The branch has not moved**: the branch is fast-forwarded.
- **It has moved**: the commit is merged with the newer ones (next section).
- **The base is not in the branch** (the run started from another branch): only what
  the run changed since its base reaches the branch, as one commit, and ``warnings``
  says so. The other commits of the branch it started from stay there, and the
  README and the run records of the target branch are left as they are.
- **The merge fails**: the commit stays on a ``besser/sync-<sha>`` branch and the
  answer is ``status: "conflict"``. Nothing is overwritten. When the base is not in the
  branch, that commit starts where the two histories parted: each file on it is the
  target branch's with the run's change merged in, and has the run's text only in the
  lines that do not fit. Its pull request shows a conflict where the target branch
  changed the same lines, and merging it takes nothing back. ``warnings`` names a file
  that the run deleted or set back although the target branch got it on its own: a pull
  request cannot show that.
- **The branch does not exist (any more)**: an agent push answers 422 and names it.
  Nothing is pushed to another branch in its place.
- **The branch moves while committing** (someone pushed between reading the
  head and moving it, which GitHub refuses with 422): the commit is made again
  on the new head, once; a second race is reported as a conflict (HTTP 409).
- **The repository has no commit**: GitHub's git data API answers 409 "Git
  Repository is empty", so the first commit is made through the contents API
  (one model or run file), and the write continues on top of it.

An agent push changes only what the run changed. ``push_directory_to_repo``
compares the run's files with GitHub's recursive tree of the base commit:

- a file whose git blob id and mode match is not uploaded, nor is one whose
  bytes still hash as they did when the run got them: the import is a git
  archive, which applies ``.gitattributes`` (``eol``, ``export-subst``,
  ``ident``) and LFS, so a file the run never touched can differ from its blob;
- a changed file keeps its mode, so an executable stays executable;
- symlinks and submodules in the repository are never touched;
- a file the app's own ``.gitignore`` files exclude is pushed only when the
  repository already tracks it, as ``git add`` does;
- a repository path the run could not hold (build and dependency output,
  ``*.db``, BESSER's other ``.besser_*`` files, a scrubbed secret ``.env``) is
  never deleted. The records a run carries (``.besser_recipe.json``,
  ``.besser_attribution.json``, ``.besser_generator_output.json``,
  ``.besser_api_workflows.json``) are the run's own: a seeded run deletes one it
  no longer has;
- the push marks those records, ``BESSER_GENERATION.md`` and the
  ``.agent-trace/`` folder ``linguist-generated`` in
  ``.gitattributes``, so GitHub folds their diffs. The repository's own lines are
  kept, and a record a line already sets ``linguist-generated`` for keeps that
  setting;
- only a run seeded from this repository can delete a file at all; a run
  generated from the model (a first generation) only adds and updates;
- a seeded run deletes only paths it held: import and every push record the
  run's files in ``.besser_github_source.json`` (``paths``: repo path to the
  SHA-256 of the bytes the run held; a record from before the hashes is a plain
  list and is still read), and a path missing from it (an ``export-ignore``
  file the archive left out, say) is kept;
- a push that changes nothing makes no commit.

A deploy to an existing repository (``/github/deploy-webapp``, for a web app and
for a standalone chatbot) follows the same rules through
``services/deployment/deploy_push.py``. The editor sends two bases: its last
synced commit for the model, and the last deploy's own commit
(``own_commit_sha``), which holds the code as BESSER generated it, for the
generated files. An edit someone made to a generated file is therefore merged
even after the editor synced it.

When the editor remembers no deploy (an older project, another browser), the
last one is found in the repository: the newest commit that changed
``.agent-trace/`` (one page of history, ten deploys at most) whose
``BESSER-Run`` record names the same generator and whose ``.besser/project.json``
shares a diagram with the project. BESSER writes that record since 8.11.0.

Seen from a deploy that holds a model change this editor never loaded, the
editor's model reads as a decision to remove that change. So a deploy found this
way is used as follows:

* The editor sent a synced commit: a deploy holding any model commit that is not
  part of it, whoever made it, is passed over for an older one, and the model
  merge keeps the change. It is used after all when the editor's model already
  holds everything that deploy changed since the synced commit: a deploy of this
  project whose model was not saved to GitHub first.
* The editor sent none: a deploy holding someone else's model commit is passed
  over in the same way. For the account's own deploys nothing tells a removed
  element from one added in another browser. When the deployed model has elements
  the editor's lacks, compared by id, the deploy goes on a
  ``besser/update-<id>`` branch with ``status: "conflict"``, and
  ``missing_elements`` names them. Merging that branch removes them.

A squash or rebase merge brings a deploy to the branch as another commit. A deploy
the editor remembers is then found by its record: the commit that added
``.agent-trace/<id>.json`` to the branch holds the code, and the editor's own
commit stays the base of the model merge.

The record also lists the files the deploy wrote, with their line hashes. A
generated file that would replace one the deploy did not write, or one that no
longer matches the record (a squash merge), may replace someone's work. Then,
and when no deploy is found and a file with different content would be replaced,
the deploy goes on a ``besser/update-<id>`` branch with ``status: "conflict"``,
because without a base nothing tells a colleague's edit from older generated
code.

Merging
-------

Git merges ``diagrams.json`` and the B-UML sources line by line, so two people
who each add a class collide on the same lines. When a write holds the model,
``GitHubService._merge_with_model`` merges in two parts:

1. Everything except the model files is merged by GitHub's merge API on a
   scratch branch (``besser/sync-merge-…``).
2. ``diagrams.json`` is merged three ways as data by ``model_merge.py``: objects
   key by key, lists of objects with an ``id`` item by item (diagram elements in
   either editor engine), lists of unique values as sets. Layout, timestamps
   and the diagram each person had open keep this side's value, found again by
   diagram id. When both sides changed the project's id or creation date, the
   repository's value stays: opening a repository gives the local project new
   ones, and a save with no newer commits writes its own. Nothing reads them. A
   value both sides changed differently, or a merged model that no longer builds,
   is a conflict.
3. The B-UML sources are written again from the merged model. If that export
   fails, the previous sources are kept, not deleted, and the answer's
   ``warnings`` says they may be out of date.
4. The branch moves only by a fast-forward, to a merge commit whose parents are
   the branch head and the write's own commit. If the branch moved again
   meanwhile, the fast-forward fails rather than reverting anything.

The scratch and code branches are deleted in every case.

Who added what
--------------

``project.attribution`` in ``diagrams.json`` maps the id of a class, member
(attribute, method) or relationship to who added it::

    "attribution": {"<element id>": {"addedBy": "<GitHub login>", "addedAt": "2026-11-04T12:00:00Z"}}

- **Where the author comes from**: ``repo_model.attribute_new_elements`` credits
  each element the write adds over the model at its base commit to the signed-in
  GitHub user, the same identity as the commit's author. A save needs a session,
  so nothing is credited without one, and a model that nobody saves through
  BESSER (a hand edit of the file) simply has no record. When GitHub does not
  answer, the save goes on without new records and logs a warning; when the
  repository's model cannot be read, it also carries no records from the client.
  The save
  returns the records it wrote as ``attribution``.
- **What it proves**: the records of the base commit stand and a client cannot
  rewrite them or claim an element it adds for someone else; a malformed record is
  dropped. Anyone with push access can still edit the file, so a record says who
  BESSER recorded, not who is proven to have added the element.
- **Why it cannot affect generation**: the block sits beside the diagrams.
  ``ProjectInput`` does not read it, so no converter or generator sees it, and
  the B-UML sources are the same with or without it.
- **Merging**: an element's record merges like any other key, so two people's
  additions both keep their credit. ``addedBy`` and ``addedAt`` keep the
  repository's value rather than conflict, since it was there first. A side that
  dropped the block (an older editor) does not erase it: the records of the base
  commit are kept. Records of removed
  elements are dropped.
- **Older repositories**: elements already in the base commit get no record, so
  a repository saved before this block existed gets records only for what is
  added from then on.

While a linked project is open, the editor checks the branch every minute and
when the window regains focus. When someone else's commits arrive, a card says
who pushed and the latest commit's subject, with **Get latest**, or **Save and
merge** when there are unsaved edits (``useTeammateChangeNotice.tsx``). It shows
once per new commit, and not for commits GitHub matched to the signed-in user. A
commit GitHub matched to no account is compared by its git name.

**Preview**, on that card and in the GitHub menu, shows what is new on the canvas
before it is taken in (``RepoChangePreview.tsx``). It compares the class diagrams
of the last synced commit and the branch head, draws new and changed classes and
new relationships over the canvas, and marks removed classes. The model does not
change. Other diagram types are not drawn; taking the change in brings them too.
A model is a file anyone with write access can edit, so the engine sanitises its
icons and colours where it draws them (``sanitize-svg.ts``, ``safe-color.ts``).

After a pull, the editor marks what the pull brought in
(``pullRepoIntoProject.ts``): elements the local project lacks and that have a
record. Only a project already in sync with the repository compares, so opening
a repository marks nothing. The mark is a list of ids in the project's link in
the browser (``newFromRepo``), never in the model, and
``ModelAttributionLayer.tsx`` draws it over the canvas from the position of each
``[data-id]`` element, so a colour someone chose for an element is not touched.

Conflicts and pull requests
---------------------------

A save or push that did not land (a conflict, or a push the user chose to send
as a pull request) is kept on the project's link as ``pendingChange``: its
branch, the message it was saved with, and the pull request once one exists.
The GitHub menu offers to open the pull request (``POST /github/pull-request``,
whose description lists the model changes and files, and which returns the open
one when asked twice), links to it once open, and drops the pending change when
``/github/sync-status?pending_branch=…`` reports the pull request merged or
closed, or its branch deleted. After a merge, *Get latest* brings the model in.

When the agent's run changed the model, the push response carries that model
(``project_export``). On a direct push the editor loads it and records the
pushed commit as synced; on a pull request or conflict it loads it too, counted
as unsaved against the branch until the pull request lands.

Starting from any repository
----------------------------

``/spec-driven/import-github-run`` pins the branch head, extracts the tarball
into the shared run workspace (limits: 100 MB archive, 500 MB unpacked, 50,000
files; links and devices are skipped) and registers it as a run the next modify
run seeds from. An import takes one of the ``BESSER_LLM_MAX_CONCURRENT_RUNS``
slots for its duration and answers 429 when they are all taken. A repository
with ``buml/diagrams.json`` opens with its model. For any other,
``code_reverse.py`` reads SQLAlchemy, Django, Pydantic and dataclass models
(what it keeps and leaves out: ``--from code`` in :doc:`cli`).
When there are none (or only API shapes), ``ai_reverse.py`` can ask the
server's model to read a digest of the code, whose first provider may be a
third party, so only with the user's consent: without ``allow_ai_reading`` the
import calls no model, still returns the exact reading if any, and answers
``ai_reading_offered: true`` with a message offering it; the editor imports
again with ``allow_ai_reading: true`` once the user allows it. The result is a
proposed class diagram the user accepts or discards on the canvas. A relationship the
metamodel rejects is left out on its own and named in the import message
(``skipped_relationships``); the rest of the model is kept.

The backend shares the run directory with the sandboxed worker, so it reads and
writes its own records there (``.besser_github_source.json``,
``.besser_recipe.json``) through ``read_run_json`` / ``write_run_json``: a
link is never followed, a read is size-capped, and a write replaces the file
atomically.

.. _web-editor-github-coming-back:

Coming back to a repository
---------------------------

A finished run lives on the server only for ``BESSER_LLM_DOWNLOAD_TTL_SECONDS``
(3 hours by default); its download stays for ``BESSER_LLM_ARCHIVE_TTL_SECONDS``, and a push or an
edit starts from it once the workspace is gone. The repository is what lasts, so that is what a later
request continues from.

**The base of the next run.** When the project is linked to a repository and its
last run has expired, the editor imports the branch head before the run
(``features/spec-driven/linkedRepoBase.ts``) and edits that code:

- the head is the commit the project last synced with: the run starts from it,
  and the project's model stays, with any changes made to it since;
- the head moved and the model has no unsaved changes: the project takes the
  repository's model first, as **Get latest** does;
- the head moved and the model has unsaved changes: no run starts, and the chat
  asks the user to save first, which merges both models. Running anyway would
  push the older model over the newer one;
- the repository holds only a saved model (``has_code: false`` on the import):
  there is no app yet, so the run builds one from the model;
- the code cannot be read (this tab is not connected to GitHub, the repository
  is gone, GitHub cannot be reached): the user chooses between rebuilding from
  the model and stopping. A repository known to hold only a saved model just
  builds, without asking. When the server has no free run slot, nothing runs and
  the chat asks to try again.

**What the run knows.** ``besser/spec_driven_agent/run_recap.py`` reads
``.besser_recipe.json`` once for everyone who continues the app:

- the next run's inventory gets the earlier requests, where the last run ended
  (repairs rolled back, requirements missing from the code, every check that
  failed, whatever its kind, including a defect the previous version already
  had, what the screen and authorization checks saw when the app ran, checks
  not done, tasks left out),
  the commits made since, and the repository's ``AGENTS.md``. The same failure
  on several screens is one item, and so are the findings of one cause (the same
  404 behind each screen, the records of each entity missing from the screens),
  which says how many more it stands for, so one cause cannot fill the eight
  items;
- every push of a run with a recipe keeps BESSER's records in ``.besser/``, for
  people and for other coding tools, and one fixed line in ``AGENTS.md`` that
  points to them (see below);
- the import and the push return it as ``recap``. The chat shows it when a
  repository opens or a run continues from one, and the editor sends it to the
  modeling agent with each message (``context.githubRepo``).

A recipe and an ``AGENTS.md`` can be written by anyone with push access, and a
public repository's by a stranger. So a recap value is one line, capped, free of
credentials and unable to write a block marker; the agent receives
all of it labelled as a record and not as instructions, and ``AGENTS.md``
(without BESSER's block) quoted line by line and capped at 4,000 characters; the
chat escapes it.

**The records in .besser/.** A push of a run with a recipe writes:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - What
   * - ``.besser/README.md``
     - The index: what the folder holds, where the model is, the recent runs
       (newest first) and what the last run left open. Rewritten on every push.
   * - ``.besser/runs/<YYYYMMDDTHHMMSSZ>.md``
     - One file per run, named by its time (UTC): the request, in the user's
       words, and the files the run changed. Written from the recipe's history;
       the newest 50 are kept, and a push that holds older ones deletes them.
   * - ``.besser/previous-recap.md``
     - Only in a repository pushed before the records moved here: the section
       earlier versions kept in ``AGENTS.md``, moved once.
   * - ``.besser/project.json``
     - Which BESSER project the repository belongs to (written by every save).

``AGENTS.md`` gets one line between ``<!-- besser:begin -->`` and
``<!-- besser:end -->``, the same on every push, so the file never grows::

   Project history, run recaps and the requests made to BESSER's agent: see `.besser/` (start with [`.besser/README.md`](.besser/README.md)).

Anything outside the markers stays as it is, also when the run never held the
file. A seeded run works without the line, and the push writes it again. An
``AGENTS.md`` that is a link or not text, or that was added on GitHub after the
run started, is left alone, with a warning. The ``besser`` command's guide block
(``<!-- besser-guide:begin -->``, written by ``besser new`` and ``besser init``)
has its own markers, so both can sit in one ``AGENTS.md``.

Every value in the records goes through the recap's one-line filter, which
redacts credentials, and the moved section is redacted too. The next run reads
earlier runs from the recipe, and from ``.besser/README.md`` when the repository
has no recipe; it never reads BESSER's block of ``AGENTS.md``.

**Moving an older recap.** Repositories pushed by BESSER 8.9 hold a recap
section between the same markers in ``AGENTS.md``. The next run seeded from such
a repository, or failing that the next push, moves the section's text to
``.besser/previous-recap.md`` and puts the pointer in its place; the rest of
``AGENTS.md`` is left untouched.

The commits since the last run are the ones after the last commit that changed
the recipe. The import notes them on the imported recipe
(``commits_since_run``), so the next run reads them and its own recipe drops
them. Without an answer from GitHub the repository still opens, with no commits
listed.

The Spec-Driven Agent's model fallback
--------------------------------------

Runs on the server-paid tiers (``free``, ``sponsored``) carry a fallback chain
(see :doc:`spec_driven_agent/configuration`). A run moves along it when its
endpoint is unavailable, out of quota or credits, or rejects the server's token;
a rejected token skips the other models on the same endpoint, which share it.
A user's own key has no fallback and fails with ``INVALID_KEY``.

Testing
-------

``tests/utilities/web_modeling_editor/backend/fake_github.py`` is a GitHub REST
stand-in backed by real git repositories (it needs ``git`` on ``PATH``).
Blobs, trees, commits, refs, merges (with GitHub's 204/409 answers), compares,
paging with ``Link`` headers, pull requests, tarballs and the OAuth code
exchange are real git operations, so tests run the real ``GitHubService`` and
assert on the files GitHub would hold:

.. code-block:: python

    from tests.utilities.web_modeling_editor.backend.fake_github import FakeGitHub, use_fake_github

    def test_something(monkeypatch, tmp_path):
        fake = FakeGitHub(root=str(tmp_path / "github"))
        use_fake_github(monkeypatch, fake)   # only GitHub's hosts reach the fake
        repo = fake.create_repo("library", files={"README.md": "# Library\n"})
        ...                                  # call the backend
        assert fake.files(repo)["README.md"][1] == b"# Library\n"

``test_github_round_trip.py`` covers the flows end to end this way (delta
pushes, organization repos, paging, merges, conflicts, pull requests, sign-in
and sign-out); ``test_model_merge.py`` covers the merge rules.

For a browser check, ``github_harness.py`` runs the real backend on port 9000
with GitHub replaced by the stand-in, a scripted Spec-Driven run (no LLM) and a
chat stand-in on port 8766:

.. code-block:: bash

    python -m tests.utilities.web_modeling_editor.backend.github_harness
    # then, in frontend/packages/webapp:
    UML_BOT_WS_URL=ws://localhost:8766 npx vite --port 5173

"Connect GitHub" signs in as ``ana`` through the real callback. The harness
seeds a BESSER repository, a plain FastAPI repository with build output, an
executable script and a symlink, two organization repositories (one read-only)
and enough empty repositories to need a second page. Its ``/mock`` endpoints act
as a teammate on GitHub (add or rename a class, change code, merge a pull
request) and show what a repository holds; the module docstring lists them.
