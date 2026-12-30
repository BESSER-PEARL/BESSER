Runs, budgets and modify mode
=============================

Budgets and caps
----------------

Every run is bounded by three soft caps, each clamped to a server-side hard cap
so a client can never exceed them. All six values are overridable per
deployment through ``BESSER_LLM_*`` environment variables (see
:doc:`configuration`); the figures below are the shipped defaults, and the live
values are exposed by ``GET /besser_api/spec-driven/config``.

.. list-table::
   :header-rows: 1
   :widths: 34 22 22

   * - Cap
     - Default
     - Hard limit
   * - ``max_cost_usd``
     - 5.0
     - 5.0
   * - ``max_runtime_seconds``
     - 2400
     - 2400
   * - ``max_turns``
     - 120
     - 150

Work is budgeted in executed tool calls, not in LLM turns: ``max_turns``
allows four tool calls per turn, for the customize loop (Phase 2) and the
repair loop (Phase 3) together, so a model that makes one call per turn gets
the same work as one that batches four (480 calls with the default 120). The
same multiple of turns (480) is kept only as a guard against a runaway loop.

Phase 2 leaves Phase 3 a quarter of each budget: it stops with a quarter of the
runtime cap and of the cost cap left, and, with auto-fix on, a quarter of the
tool calls (Phase 2 may make 360 of the default 480). Phase 3 uses that share
for its checks, the requirements judge and the repair loop (with auto-fix off,
the time and spend shares are kept for the checks and the judge). A Phase 2
that uses its share of any of the three hands off to validation, and its
trace's Phase 2 ``phase_exit`` names the share in ``stop_detail`` (``time share
used``, ``cost share used`` or ``tool-call share used``). A handed-off run
completes only when validation finds nothing left and no checklist item is
still open or blocked: an item no check closes is reported as not confirmed,
not repaired, so the run is reported as handed off, never as plainly
completed. A run cut at a share with no checklist at all (the planning pass
failed or was skipped) is reported as handed off too, as nothing shows the work
it was doing was finished. Only a Phase 2 that reaches the cap itself (a
Phase 1 that ran past it, or a cost cap whose dollars left cannot pay for the
next request) stops as ``timeout`` or ``cost_cap``.
Spend is also checked before each customize and repair request, not only
between them: the request's ``max_tokens`` is capped to what the dollars left
under the limit of its phase (Phase 2's share, or the whole cap for repair) buy
at the route's output price, after its estimated input (priced at the higher of
the input and cache-write rates, so cache reads never make it optimistic). When
they buy less than 4,096 output tokens (``MIN_OUTPUT_TOKENS``) the request is
not sent: Phase 2 stops as above, and a repair attempt ends as on its own cost
check. One request can then pass the cap only by the error of its input
estimate. A route priced at $0 sends its requests unchanged.
Phase 3's time share is held back while Phase 2 runs and released when Phase 2
returns, so the formatting between the phases has it too. The quarter is ``_PHASE3_BUDGET_SHARE``,
sized from recorded runs: where Phase 3 repaired, it made a median quarter of
the run's tool calls, and a quarter of the 2400 s cap covers most recorded
validation phases.

Verifying is not stalling. Phase 2 hands off early (``stop_detail`` starts
``inspection handoff``) only after 20 tool calls in a row that changed no source
and returned nothing new: a read of new content, a checklist or test change, or
any other successful result not seen before (digits and UUIDs are ignored, so a
new port, id or timestamp does not make a repeated command new; a failed call
or a command that exits non-zero is never new). The model is first shown a
reminder, with its open checklist items, and the handoff comes no earlier than
the next turn; a source change starts a new stretch, with its own reminder.
After 40 calls without a source change it is reminded to implement.

A modify run that has changed the app is also held to its edits. A change to
the app is a landed write, or a shell edit as ``shell_edited_files`` sees one,
to a file there at the start, a file a checklist item names, or a new file the
app names by path (an import, a quoted path, or its file name with suffix, in one
of those files or in a new file named so); a new file nothing names that way (a
check script the run wrote for itself, even one called ``run.mjs`` while a
README says "run") is not one, and neither is new command output. After 12 tool
calls with no change to the app the model is reminded, once per stretch, with
its open checklist items, to close the finished ones, that ``validate_app`` is
the check, and that the run moves on to its final checks if it changes nothing
more. After 24 such calls Phase 2 hands off (``stop_detail`` starts ``edit
handoff``); Phase 3 still builds, boots and checks the app. A file's first read
since the last change to the app prepares the next edit and is not counted; a
repeat read is. A run still reading before its first change, and a create run,
are not counted.

The model is told what is left. When half, three quarters and nine tenths of
Phase 2's share (of the tool calls, the time or the spend, whichever is
furthest along) are used, a short reminder after that turn's tool results gives
the tool calls, minutes and, for a priced model, dollars left before validation
(and, with auto-fix on, repair) takes over, and asks the model to record what it cannot finish as
blocked. It is never part of the system prompt, which stays byte-identical so
the provider's prompt cache keeps serving it.

When a run hits a cap it still returns whatever it has produced so far — the
cap is surfaced as a non-terminal warning before the final result, not as a
hard failure.

The worker admits tool calls in model order up to the remaining allowance before
scheduling a batch. Excess calls receive a skipped result, preserving call IDs
in the conversation and the share reserved for repair. Queued tools check for
cancellation again before dispatch.

The budgets are also checked at turn boundaries: tool calls first, then
cancellation, then elapsed time, then spend — and the cost check runs *before*
the next request is sent, so Phase 2 cannot overshoot its share by one more
billable call. A single warning is logged at 80% of Phase 2's cost share. While
Phase 2 runs, its LLM calls and commands treat the start of Phase 3's time
share as the cap.

The runtime cap and cancellation also hold *inside* a turn. LLM calls and the
agent's own commands stop 30 seconds before the cap. Every LLM call of a run (the customize and repair turns, generator
selection, planning, model sync, requirement extraction and judging) gets as its
timeout that time left, never more than its usual timeout, and is not started
with less than 20 seconds left: requirements a judgment would have checked are
reported as not checked for lack of time, an unknown rather than a failure. The
provider SDKs apply a timeout to each wait for data, not to a whole response, so
a streaming call is also closed when the time left runs out; its partial reply,
a half-written tool call included, is dropped. A call stopped by the cap or a
cancellation is reported as such, not as a provider error, and never moves the
run to a fallback model; a provider error (an exhausted quota, an unknown model)
stays one. Every command a run starts (``run_command``,
the scaffold's install, the validators, the build and
type checks) ends by the cap at the latest, and a check or a tool cut by the cap
says so rather than reporting its own timeout. Those last 30 seconds are left to
formatting the output and to Phase 3's checks, which start while at least 10
seconds remain before the cap, so a repair whose turns ran out of time is still
checked, not thrown away. Writing the recipe, report and checkpoint and packing
the download start no command and take seconds; they may end a few seconds past
the cap, which the watchdog's grace (``BESSER_LLM_WATCHDOG_GRACE_SECONDS``)
covers.

The run card says what the run is doing in every phase (the ``step`` event,
see :doc:`api`): planning, each Phase 2 turn named from its tool calls (reading
the code, editing a named file and the checklist item that names it, running
the app's checks, testing it through its API, running a command the agent
wrote), and each Phase 3 check, judge call and fix attempt. No sentence quotes
the model's own text. The agent's checklist reaches the card as the
``checklist`` event, with each item's state.

.. _spec-driven-finish-now:

**Finish now.** ``POST /besser_api/spec-driven/finish/{run_id}`` tells a run to
stop working and go to its final checks with what it has. Phase 2 reads the
request at its next turn boundary (the tool calls of the turn in progress still
run) and hands off to Phase 3 the way the edit handoff does, with the stop
detail ``finished early at the user's request``; Phase 3 then validates and
packages the result as usual, but makes no repair turn even when auto-fix is
on: its findings, unfinished checklist items among them, are reported as they
are. It
works for create and edit runs and changes nothing once Phase 3 has started.
The run record's ``stopped_by`` is ``finished early at the user's request`` and
its ``not_done`` lists the checklist items neither done nor dropped;
``BESSER_GENERATION.md`` says the same (``ended: finished early at the user's
request`` and a ``Not done`` line), and the ``done`` event carries
``finishedEarly: true``. Unlike a cancel, the result is checked.

A cancellation — from ``POST /besser_api/spec-driven/cancel/{run_id}``, a closed
connection, the abandonment timer or the runtime watchdog — takes effect at
once: the command running at that moment is killed with every process it
started (its whole sandbox on Linux, its process tree on Windows and macOS) and
the tool reports ``Command stopped: the run was cancelled``; a streaming LLM
response is closed and its socket shut down. A non-streaming LLM call that is
already in flight still runs to its end, which its timeout bounds. The run then
writes its checkpoint, recipe and report as it does at any other stop. A run the
watchdog stopped is not reported as cancelled: it ended at its time limit.

Only the paid LLM calls count against the budget: generator selection, the
planning pass, a modify run's model sync, the customize loop, requirement
extraction and judging, and any Phase 3 fix turns. The deterministic scaffold, the
validators, and the download are free. A spent cost cap or an exhausted provider
quota therefore stops only those calls: Phase 3 still runs its checks and the
boot-and-create probe while time is left, so a defect the run left behind is
reported as a blocker, and the requirements judge and the repair turns are
skipped.

.. _spec-driven-durable-runs:

Durable runs
------------

A run is owned by the server, not by the browser connection. A background task
consumes the run to completion; every SSE frame is assigned a monotonically
increasing sequence number and stored before any subscriber sees it. That makes
runs survive a dropped connection:

- ``GET /besser_api/spec-driven/runs/{run_id}`` returns the run's lifecycle
  metadata (never the request or the API key). A run that ended in ``done`` is
  ``succeeded`` when its run record's ``outcome`` is ``completed``, the outcome
  itself when it is ``completed_with_blockers`` or ``completed_unverified``,
  ``partial`` when the ``done`` event sets ``incomplete``, and ``cancelled`` or ``abandoned`` when a
  cancel or the server's stop ended it. An event stored before the ``done`` event
  carried ``outcome`` reads ``succeeded`` or ``partial`` as before.
- ``GET /besser_api/spec-driven/runs/{run_id}/events?after=N`` replays every
  frame after sequence ``N`` and then follows the live producer. Native
  ``EventSource`` clients can use the ``Last-Event-ID`` header instead; the
  larger of the two cursors wins, so a stale query value can't replay
  duplicates. A resumed run drops the previous attempt's frames but keeps
  numbering from where it stopped, so a cursor from that attempt replays the
  whole new attempt. A finished run's events are deleted after
  ``BESSER_LLM_DOWNLOAD_TTL_SECONDS``; its status record stays for 24 hours,
  as long as its workspace can be resumed (longer when
  ``BESSER_LLM_ARCHIVE_TTL_SECONDS`` is), so numbering continues after that too.
  Once its events are deleted, ``/events`` and ``events.json`` answer ``410``
  (Gone) while the status endpoint still answers; after that all three
  answer ``404``.

.. code-block:: bash

   # What happened to this run?
   curl https://<host>/besser_api/spec-driven/runs/<runId>

   # Replay everything after sequence 42, then follow the live stream
   curl -N -H 'Accept: text/event-stream' \
     'https://<host>/besser_api/spec-driven/runs/<runId>/events?after=42'

Losing *every* subscriber starts a grace period (default 5 minutes) before the
producer is cooperatively stopped — which bounds unattended BYOK spend. A
client polling ``events.json`` counts as present: the run is stopped only when
no stream is open *and* no poll arrived within the grace period. When
the event store itself refuses a frame (a full disk, a lock held past its
timeout), the frame is tried again for 30 seconds while the run goes on. When it
is still refused, or the backend stops, the run's worker is cancelled (as above, the
command it is running is stopped at once), and its concurrency slot is freed only once the worker has stopped;
the run is recorded ``failed`` (``interrupted`` on shutdown). If the store refuses
that too, the run is settled the next time it is read or followed once the store
writes again: ``interrupted``, with the ``worker_lost`` frame described below.

When the process receives SIGTERM (a deploy, a container stop), it starts no
new run: ``POST /besser_api/spec-driven/generate`` and ``.../resume/{run_id}``
answer ``503`` with a ``Retry-After`` header (30 seconds); a retry carrying the
``Idempotency-Key`` of a run already started still rejoins it. Each live run
ends at once with its terminal ``error`` frame (code ``INTERNAL``) carrying
``cause: "shutdown"`` and ``resumeAvailable``, is recorded ``interrupted``
(``terminalEvent`` ``shutdown``), and its worker is cancelled; the frames the
worker still sends are dropped. Its event streams then end, so the server no
longer waits on them; the process itself exits once each cancelled worker
thread has stopped. A run the process lost
without that frame (killed by SIGKILL or the kernel's OOM killer) is found
still running by the next start, which marks it ``interrupted`` and ends its
event log with the same frame carrying ``cause: "worker_lost"``. ``cause`` is
additive: a client that ignores it reads ``INTERNAL`` as before. In both
cases ``resumeAvailable``, like the status record's, says whether a checkpoint is on disk;
``POST /besser_api/spec-driven/resume/{run_id}`` can then continue them from
their checkpoint when the client re-supplies the request body. Resume relies on
the checkpoint written after every tool-use turn (see :doc:`how_it_works`): it
refuses to resume against a project whose fingerprint has changed, and seeds
the already-spent cost so a crash-and-resume cycle cannot double the bill.
A run stays in flight until the clean-up after its stream (removing what it
installed, which rewrites its checkpoint) has finished, so a resume sent in
that moment answers ``409`` with a ``Retry-After`` header (a cancel sent then
answers ``not_found``, as for any finished run); retry it after that delay.
The resumed run continues the interrupted one: the same checklist (shown again
in its prompt), requirements, generator-file tags, routed stack and record of
successful writes, a modify run's model change and seed-run findings, and a
fresh model-contract check. A resumed edit is recorded as one (``mode``
``modify``, its ``base_run_id``) and keeps the open items of the result it edits. It also keeps the interrupted run's allowances: the
tool calls already made without new information or without a source change
(a change to the source since the checkpoint resets them, as any source change
does), the end-of-turn nudges and output-truncation retries already used, and
the blocker sets a repair already reached, so a run cut while stalling hands off
at the same call count as one that was not cut. In the recipe's history it
replaces the interrupted attempt's entry instead of adding one.

An edit that fails before it changed a file is a failed run: it delivers nothing, and the
result it started from stays the one the next edit uses. Once it changed something, that is delivered as
incomplete.

A resume that fails (a changed project, a rejected key, a provider error)
leaves the interrupted run's workspace, checkpoint and download in place, so
it can be resumed again with the right input until the 24-hour temp cleanup
removes it. A resume refused before its checkpoint is accepted (a changed
project or instructions, an unreadable checkpoint, a malformed key or project)
also leaves the stored run as it was: its status, its events and its ``done``
frame, and its workspace and checkpoint byte for byte (installed dependencies
included). The refusal is streamed only to the caller that asked, without
sequence numbers, and names no server path. The resume response opens only
after the checkpoint is accepted, so a resume waits that long before its
stream starts. The previous attempt's frames are replaced only once the checkpoint is
accepted, which the new attempt's stream shows as a ``step`` "Resuming from the
saved checkpoint". A finished run whose ZIP cannot be written (a full disk) is tried
once more after freeing what the run installed; when that fails too, it ends in a
``done`` event with ``incomplete`` set, its download answers ``404``, and its files
stay for an edit or a push. Likewise a run that fails or is cancelled after writing a
checkpoint keeps its workspace, so an abandoned run that reports
``resumeAvailable: true`` can be resumed.

Every run, phase, tool, findings, architecture and model event of a run reaches its event
log: when the store falls behind, the worker waits for it (up to 30 seconds per
event) instead of dropping one. Only text deltas and cost ticks are dropped when
it is full; the ``cost`` frames then carry ``droppedEvents``, the number left
out so far, and the server logs a warning. An event of the other kinds that
still finds no room after its 30 seconds is lost: it is logged at error with
its kind, and the ``cost`` frames carry ``lostEvents``, the number lost so far
(absent when none were), since the stream then misses real progress.

.. _spec-driven-run-access:

Who can act on a run
~~~~~~~~~~~~~~~~~~~~

No spec-driven route checks who is calling. The run id is the only authority:
whoever holds it can read the run's status, replay its events, download its
output, cancel it, resume it, seed a modify run from it, preview a change
against it and push its files to GitHub (to a repository of the pusher's own
GitHub session). A run id is a ``uuid4`` (122 random bits), so it cannot be
guessed, but it travels in URL paths (status, events, download, cancel,
resume), and so in proxy and server access logs, and in request bodies
(``base_run_id`` of a modify run or preview, ``run_id`` of a push). Treat it
like a bearer token: share a run id only with someone who may do all of the
above. Whether runs should also be bound to an account is a maintainer
decision.

What a run publishes never names its run id. The download, the GitHub push and
the run trace name the run by its *public id*: the first 32 hex digits of
``HMAC-SHA256(BESSER_PUBLIC_RUN_ID_SECRET, run id)``, which cannot be turned
back into the run id. It is what the recipe (``run.run_id``,
``run.base_run_id``, ``run.seed_source.run_id``, ``history``,
``record_run_id``, ``open_items``), the run log, the Agent Trace record and its
file name, the attribution state, ``.besser/delivery.json``, the commit
trailers, the ZIP's file name and the run trace carry. The ``spec-driven run
start`` log line gives both ids, so an operator can map one to the other.
Files written before this change name their run by its run id; they are read
as before.

.. _spec-driven-run-evidence:

What the server keeps of a run
------------------------------

The recipe (``.besser_recipe.json``) ships in the download, so it is bounded:
over 128 KiB it is shortened, and its ``recipe_shortened`` section counts what
was cut and says so in ``note``, for example *kept 5 of 109 tool calls*. The run
log (``.besser_trace.jsonl``) stays in the workspace and is deleted with it,
after ``BESSER_LLM_DOWNLOAD_TTL_SECONDS``.

Who owns a run (:ref:`spec-driven-run-ownership`) is kept as the SHA-256 of its
principal, never the principal itself, in ``besser_llm_<run id>.owner`` beside
the run's workspace. It is deleted once the run's download is gone, and a run
with no download keeps it ``BESSER_LLM_ARCHIVE_TTL_SECONDS`` from its start;
nothing else about the principal is stored or logged.

The server keeps a run's full record only when the operator asks for it, by
setting ``BESSER_INCIDENT_LOG_DIR`` (a blank value counts as unset). Each run
started through the backend then appends to
``<BESSER_INCIDENT_LOG_DIR>/runs/<run id>.jsonl`` as it goes, so a run that is
cancelled or crashes keeps what it did up to then, and a shortened recipe adds
*full record kept server-side under run <public id>* to its note (the file
itself is named by the run id; the start log line maps the two). Files are kept
``BESSER_LLM_RUN_EVIDENCE_RETENTION_DAYS`` days (30); ``0`` turns the record
off (a negative value counts as ``0``) and then the cleanup removes nothing, so
older files stay until the operator deletes them. A run driven from Python with
``LLMOrchestrator`` writes none unless it passes ``run_evidence``, a callable
that receives each record. The record is written only with the run log
(``BESSER_LLM_ENABLE_TRACING``, on by default).

**What it contains.** One JSON line for every record of the run log, with
``phase`` added. That is personal data of the user and of what the agent read:

- the first 500 characters of the user's request (in ``run_start``) and the
  requirements read from it (in ``requirements``);
- every file the agent wrote or edited, whole up to 64 KiB (``write_file``
  content, ``modify_file`` old and new text);
- up to 16 KiB of every tool result, the text the model read: the contents of
  files it read, including files of an imported repository and files the user
  uploaded, command and test output, API responses;
- each tool call's turn, ``batch_index`` (its place in the turn's calls),
  ``success``, ``status`` and ``seconds`` (how long the tool took), the
  validation findings, the phases and their token counters, and each
  compaction or eviction of the history.

It does not contain the conversation with the LLM (the prompts and the model's
messages).

- **Caps.** Any one string is kept up to 64 KiB (its first and last 32 KiB
  beyond that). A tool result is kept up to 16 KiB, its first and last 8 KiB.
- **Redaction.** Every string is redacted before it is cut: first the user's
  own key and every token or password the server holds (the LLM tiers' tokens,
  the demo token, ...), then the rules of the run's events and of a generation
  trace: provider tokens, private keys, ``.env``-style assignments, credentials
  written as quoted literals in code (``apiKey = "..."``), URL passwords
  (``https://user:password@host``), ``Authorization``, ``Cookie``,
  ``Set-Cookie`` and ``X-...-Key`` / ``X-...-Token`` headers, token fields and
  JWTs, and ``test_api`` header values. A tool result in JSON is redacted with
  its text unescaped, so the line rules see real lines.
- **Access.** A run's shell never sees the folder: the sandbox masks
  ``BESSER_INCIDENT_LOG_DIR``. Whoever can read the folder on the host can read
  the records.
- **Size.** Measured on production runs, a record is about 0.2 to 1.6 MB
  (0.7 MB on average).

While a run is working, each warning its worker logs carries
``run_id=<run id>``, as the ``spec-driven run start`` and ``run end`` lines do.

.. _spec-driven-modify-mode:

Modifying a previous run
------------------------

A run can also be **incremental**. With ``mode: "modify"`` and a
``base_run_id`` naming a previous, still-downloadable run, the new run's
workspace is seeded from that run's generated files and edited in place instead
of being rebuilt from scratch. Phase 2 is never skipped for a modify run — you
asked for a change, so a change is made.

The base's workspace is kept for ``BESSER_LLM_DOWNLOAD_TTL_SECONDS`` (3 hours by
default) and its ZIP download for ``BESSER_LLM_ARCHIVE_TTL_SECONDS`` (24 hours).
Once the workspace is gone, the run is seeded from the download instead: it holds
the same source tree and the run files a later run reads (``.besser_recipe.json``,
``.besser_attribution.json``, ``.besser_generator_output.json``,
``.besser_api_workflows.json``), and it is
unpacked with the checks of an uploaded archive (no path outside the workspace, no
links, size and file-count limits; of a file's mode only its execute bits are
kept, so ``mvnw`` or a ``*.sh`` script stays executable). The GitHub source record
of a run started from or pushed to a repository (``.besser_github_source.json``,
the commit and the files it held) is not in the download; it is kept beside it and
restored, so a later push still knows which commit the files came from. It is still
a modify run. A download that cannot be unpacked is treated like a failed copy: the
run warns and rebuilds; one removed while being opened counts as expired. Of a ZIP
uploaded through ``/spec-driven/import-generated-code`` only the user's files are
used, never BESSER run records inside it.

When neither is left (or the base's output was a single file, not a ZIP) the runner
warns and falls back to normal from-scratch generation rather than failing the
request; the recipe's ``run.mode_reason`` says ``previous result expired, rebuilt
from scratch`` and the ``done`` event's ``mode`` is ``create``. A client can learn
this before starting: ``/preview`` with ``mode: "modify"`` and the ``base_run_id``
returns ``base_available`` (``false`` when the run would rebuild). The editor avoids
the rebuild for a project linked to GitHub: it starts the run from the repository
instead (see :ref:`web-editor-github-coming-back`).

The server admits two runs on the same base, and the editor makes the one that
finishes last the base of the next edit. So the editor starts at most one run per
project across the browser's tabs: a tab holds the project's Web Lock from the
start of a run (or the adoption of one after a reload) until the run ends, and
the browser drops it when the tab closes or crashes. A second tab asking for a
run meanwhile is told the project is running in another tab. The lock is
per browser profile: another browser or device is not covered.

Validation of a modify run is proportional to its request: it keeps the previous
run's requirement verdicts, judges only the requirements of the messages since
that run and those whose files changed, and reports a requirement the previous run
had left open as still open rather than as a blocker of this run, unless the new
messages ask to finish it (see
:ref:`requirements of a modify run <spec-driven-modify-requirements>`). The build, type-check, boot and runtime
gates apply as in any run.

The other findings are compared with the previous version the same way. The
seed recipe's ``validation_issues`` are the previous version's findings
(``_seed_baseline``, kept in the checkpoint), and so are the checks
``validate_app`` runs on the tree Phase 2 starts from, unless the run already
changed the model or the files (a model change, model sync or regeneration): a
defect that change introduced is this run's. The seed's blockers still open
Phase 2's issues, as ``Unresolved from the previous run:``, once: one that
``validate_app`` reports again is listed only by ``validate_app``. In Phase 3 a
defect the previous version already had is reported as ``open since the previous
version: <finding>``: not confirmed, so the run is not verified, but not a
blocker of this run and not repaired. A later modify run forwards it again.
Findings are matched by what they test, as Phase 3 attempts compare them (a
runtime finding by its kind, backend and route and the error seen there, any
other with its line numbers masked), never by text alone: a new error on the
same route is this run's. A fix run keeps the severity of a finding that matches
its reported failure or that stops other checks from running (``application
startup:``, ``mapper config:``, ``missing module:``, ``tsc [``, a syntax error),
and labels nothing when the reported failure names no entity. A blocker of the kinds that say the app no longer starts,
creates a record or builds (``application startup:``, ``mapper config:``,
``missing module:``, ``create contract:``, ``read contract:``, ``action call:``,
``tsc [``, ``frontend build [``), or a workflow of the previous version that fails
now (``regression:``, below), that the previous version did not have, where
that check could run on it, is a regression: it stays a blocker, the run ends
``completed_with_blockers``, the recipe lists it under ``seed_regressions``, and
the incomplete reason names it first ("New since the previous version, a
regression: ...").

Every run records the class diagram it was given in the run's
``.besser_recipe.json`` as ``model.user_model``: classes (abstract, parents,
attributes with their type and optional/required), enumerations with their
literals, and associations with their ends and multiplicities. A modify run
compares the current diagram with it before any LLM call. When anything
changed, the agent receives the list of changes, for example
``Booking.bookingNumber type str -> int; Person.phone removed; association
handledBy: Booking.handledBy[1..1] - ... -> Booking.handledBy[0..1] - ...``,
in its project inventory and as a Phase 2 issue, with the instruction that the
new model wins. In a fix run it follows the reported failure. The user's own
request text is not changed. The list covers classes (added, removed, renamed,
abstract, parents), attributes (added, removed, renamed, type,
optional/required), enumeration literals and association ends; methods and
OCL constraints are not compared. Elements are matched as described in
:ref:`spec-driven-preview-model-change`, so with editor ids a rename reads as
``class Book renamed to Publication``. A base run recorded before this existed
only names its classes, and those include classes the agent added itself, so
it gets no change list (logged as a warning).

What the change removed or renamed (a class, an attribute, an association end, an
enumeration literal) is also taken off the checks of earlier runs, so no check asks
the agent to bring it back. A previous requirement whose text names such an element,
with a class that holds it (the attribute's class or a subclass, the literal's
enumeration or a class with an attribute of that type), is retired by the request,
as one a new message replaces (see
:ref:`requirements of a modify run <spec-driven-modify-requirements>`): for example
``Party.fax removed`` retires "customers are listed with their name and fax number"
when ``Customer`` inherits from ``Party``. A previous API workflow about it is
retired too (see :ref:`spec-driven-recipe-size`). The run's entry in the recipe's
history keeps the removed and renamed elements as ``model_removed``, and the next
runs' inventories list them with the instruction not to bring them back.

Bringing generated files up to a changed model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the model changed and the app's backend came from ``generate_fastapi_backend``,
the generator runs again on the new model before Phase 2, and its output is
merged into the app file by file, like ``git merge``: untouched files become the
new output, edited files keep their edits and get the model change, and only
what cannot be merged is left to the agent, with a precise note. The base of
the merge is the generator's output as it was written, stored in
``.besser_generator_output.json``, which travels with the app in the seed, the
ZIP and the GitHub push. See :doc:`regeneration` for how it works, the records
involved, worked examples and the measured results.

After Phase 2 a deterministic check compares the FastAPI backend
(``sql_alchemy.py`` and the ``<Class>Create`` schemas in
``pydantic_classes.py``) with the changed attributes. A removed attribute still
defined, an added one missing, a type still declared as the old one, or an
optionality the code contradicts is a ``model conformance:`` blocker for the
Phase 3 fix loop (see :doc:`validation`). For another stack the check is
reported as not run.

The same comparison is available before the run: ``/preview`` returns it as
``model_change`` (see :ref:`spec-driven-preview-model-change`), so a client can
ask whether to update the existing app or start fresh when the model changed a
lot.

A repository that was pushed to GitHub by a previous run can be brought back
the same way: ``POST /besser_api/spec-driven/import-github-run`` re-imports it
as a run whose ``run_id`` can then seed a ``mode: "modify"`` run. See
:doc:`api` for both request shapes.

A push keeps the run history in the repository's ``.besser/`` folder: an index
(``.besser/README.md``) and one file per run under ``.besser/runs/``, of which
the newest 50 are kept. ``AGENTS.md`` gets one fixed line that points there, so
it never grows; a recap section an earlier version left in ``AGENTS.md`` is
moved to ``.besser/previous-recap.md``. Layout and rules:
:ref:`web-editor-github-coming-back`.

.. _spec-driven-planned-architecture:

The planned architecture
------------------------

When the request sets ``planArchitecture`` (the project's *Plan the architecture before
generating* option; opt-in, off by default), a run plans the parts of the app and what each
one uses, before the LLM writes code: frontends, backends, databases, external services,
agents, language models. Without it there is no such call and the prompts are the same as
before.

**What is asked.** One forced call (``submit_architecture``, on the planning model, the primary
one if that fails) after Phase 1 and before the gap analysis. What is known is not asked for:
the plan starts from the components the generator wrote (a React frontend, a FastAPI backend
and a database for a web app, plus the project's agent), and the model answers only with the
components and connections to add and the components to remove. It has its own call so that a
bad plan cannot cost the run its checklist.

**What it is used for.** The plan is a section of the planner's and the coding agent's prompts,
and what the app does not have yet becomes a checklist item. Nothing checks afterwards that
the code matches the plan: the diagram shows what was planned, not what was built.

**The diagram.** The plan becomes a Component diagram: a component per part (a ``Database`` or
``LLM`` of the agentic profile, an ``AgenticComponent``, an external component, or a plain one),
a provided and a required interface where the connection names one ("REST API"), else a
dependency, and a «uses» edge from an agent to its model or database. The diagram carries
``plannedBy``, the public id of the run.

**When it is sent.** As soon as the plan is settled, in an ``architecture`` event that carries the
diagram itself, while the run goes on. The event is kept and replayed like the run's others, so
a client that reconnects, or follows a run that was stopped or failed, still gets it. A resumed
run sends it again with the same diagram id. The ``done`` event's ``architecture`` repeats the plan
and says where to fetch the diagram, for a client that missed the event. The run never waits for
the user and never reads the diagram back: changes made to it during the run count from the
next run.

**In the editor.** A ``planned`` diagram is put in the project once per run; one the user edited or
deleted since is left as it is. An ``updated`` one is offered on the run card. Neither counts as a
change to the model the run started from.

**On GitHub.** The push does not add the diagram: it is saved with the project's model once the
project holds it. A push of a run that changed the class model writes the project as the run
received it, with the editor's Component diagrams when one of them was planned by a run.

**Edits.** A modify run starts from the project's diagram that carries ``plannedBy`` (the last
one when there are several), with the changes the user made to it, else from the plan in the
previous run's recipe. Most edits change nothing (``unchanged``). When one does, the new version
keeps the diagram's other elements, ids and positions. A Component diagram without ``plannedBy``
is the user's: it is neither read nor changed.

**Failures.** A plan that cannot be had (no answer, no budget left, no component in it, or no
valid Component model) is logged, recorded as ``failed`` and said on the run card
at that moment. The run goes on as if the option were off. The recipe's ``architecture`` holds ``status`` and, unless it
failed, the ``components`` and ``connections``; a resume takes the plan from the checkpoint.

.. _spec-driven-run-trace:

The run's trace
---------------

A run is recorded in the project's trace (:doc:`../buml_language/model_types/traceability`)
like a traced generation when the request sets ``traceabilityEnabled`` (the project
records traces; opt-in, off by default): the ``done`` event carries a trace-file fragment
(``trace``, ``projectId`` null, ``schemaVersion`` 6), and the same JSON ships in
the download ZIP as ``.besser_trace_model.json``. Otherwise the run builds no trace:
``trace`` is ``null``, the ZIP has no ``.besser_trace_model.json`` and no requirement
item has a ``traceRef``. A run keeps three records of
itself, with three names: the *run log* (``.besser_trace.jsonl``, for debugging,
see :doc:`how_it_works`), the *Agent Trace record* (who wrote which lines, below)
and this *run trace*, a ``TraceModel``. The run trace is built at the end of the
run from the other two, the recipe and the delivered files
(``besser/spec_driven_agent/state/trace_model.py``), so it is the same after a
resumed run.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Element
     - What it records
   * - ``CodeGeneration`` ``spec-driven:<public id>``
     - The run, performed by the ``Agent`` "BESSER Spec-Driven Agent" (with the
       BESSER version) and the ``Person`` named by ``actorName``. Its status is
       ``SUCCEEDED`` when the customization loop finished (unresolved findings
       are in its log records), ``CANCELLED`` or ``TIMED_OUT`` when it was cut
       short by a cancellation or the time cap, ``FAILED`` otherwise (provider
       error, cost or turn cap).
   * - Reads
     - One root ``ModelArtifact`` per diagram the run read (the diagram id as
       element id, the B-UML metaclass as type), the instructions as a
       ``PromptArtifact``, and the requirements the editor sent, by their own ids.
   * - ``CodeGenerator`` tool calls
     - One per generator run: Phase 1, a generator tool the LLM called, a modify
       run's regeneration. ``RuleEvidence`` links go from the models it read to
       its files and, for the generators that record line ranges, from each
       element to its lines.
   * - ``LLM`` tool calls
     - One per agent turn (Phases 2 and 3), with the model that served it, the
       provider, and the tokens of that turn, from its start to its LLM response
       (input counts cache reads and writes; a context compaction before the
       request is part of the turn). The LLM calls a phase made outside its turns
       (generator selection, planning, Phase 3 validation, the judge, the runtime
       gate's checks) are one more call when they used tokens. A turn's tool
       calls (arguments without file bodies), validation findings, gate outcomes
       and the run's final findings are its log records, at most 40 per call and
       500 characters each, redacted.
   * - Code versions
     - Every file version the run produced, with its SHA-256 (content kept up to
       1 MB per file, 4 MB in all, with its credentials redacted as in a traced
       generation). A file the LLM wrote is linked from the prompt
       with ``AIEvidence``, at the line ranges the attribution gives to this run's
       LLM; a generated file the LLM then edited is a new version whose
       ``revisionOfId`` is the generator's version, which keeps the generator's links.
   * - ``RequirementExtraction`` ``spec-driven:<public id>:requirements``
     - Only when the run extracted the requirements itself: one LLM call with the
       extraction's tokens, writing one ``RequirementArtifact`` per requirement
       (id ``<public id>:R<n>``), each linked from the prompt.
   * - Judge's verdicts
     - One LLM call whose log records are the verdicts. A requirement found
       implemented is linked to each cited line (or file) with ``AIEvidence`` resting
       on its verdict and confidence 1, one partly implemented with confidence 0.5;
       the confidence's explanation is the verdict. A requirement found missing, or
       that no verdict settled, has no link: as for a model element, a requirement
       without a link is one the code does not realize, and its verdict says why.

A run that fails before its ``done`` event sends no trace; the editor records it
from its stream under the same operation id. Known limits: a modify run's edit of a
file from the previous run is a new version without ``revisionOfId`` (the previous
version lives in the earlier run's trace); the judge's tokens are counted in the
phase's call for the LLM calls outside the turns, not on the call holding its verdicts.

.. _spec-driven-agent-trace:

Who wrote which lines (Agent Trace)
-----------------------------------

Every run ships an `Agent Trace <https://agent-trace.dev/>`_ record (spec
version ``0.1``, MIME type ``application/vnd.agent-trace.record+json``) at
``.agent-trace/<public id>.json`` (see :ref:`spec-driven-run-access`), in the
download ZIP and in the GitHub push. It
lists each text file of the delivered tree with line ranges and who wrote them:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Contributor
     - Lines
   * - ``ai`` with ``model_id``
     - Written or modified by the LLM. ``model_id`` is ``provider/model``, the
       model that served the run (after any fallback switch). The
       conversation's ``related`` entry ``urn:besser:run:<public id>`` names the
       run, so a range can be traced back to the run's events.
   * - ``unknown`` (generator)
     - Unchanged from a deterministic BESSER generator's output. ``related``
       names the generator and BESSER version
       (``urn:besser:generator:django@<version>``). Files and lines the
       harness writes itself (the ``.gitignore``, the frontend build
       configuration, Dockerfiles, ``.dockerignore`` files and README of the
       scaffold repair, secret redaction) are attributed the same way, under
       the name of the step that wrote them, and so is a package manager's lock
       file (``package-lock.json``, ``yarn.lock``, ``poetry.lock``, ...)
       whoever ran the install (``package_manager``), the text files of a large
       folder that commands filled, this run's or an earlier one's (``package_manager``
       too, but not a file the run wrote there with a write tool), and the lines a GitHub
       push writes (the README title of a new repository, ``.gitattributes``
       entries; ``besser_push``). The contributor also carries
       ``"org.besser-pearl": {"kind": "generator", "generator", "besser_version"}``:
       Agent Trace 0.1 has no generator type, so ``unknown`` with a generator
       is deterministic generator output, not unknown code.
   * - ``human``
     - On a run that continues from a previous run or a GitHub import: lines a
       person changed in between. When the run continues from a GitHub import,
       a file changed by the commits of one person since the last run names
       them under ``org.besser-pearl`` (``login``, ``commit_sha`` of the latest
       such commit, ``committed_at``); a file two people changed stays anonymous.
   * - ``ai`` with ``org.besser-pearl`` kind ``ai_external``
     - Lines a commit made with another AI coding tool changed, named by its
       ``AI-Tool`` trailer or the ``Co-authored-by`` address of a known tool
       (``tool``: ``claude``, ``cursor``, ``copilot``, ...).
   * - ``unknown`` (no generator)
     - Code carried over from a repository pushed before attribution existed.

A contributor restored from an earlier record (below) also carries
``matched_from_trace``, the run whose record it came from.

Ranges refer to the files as delivered and carry a ``content_hash``
(``sha256:``) so moved code can be found again. ``metadata["org.besser-pearl"]``
holds the public id, the base generator, the model id, and per author
(``generator``, ``ai``, ``human``, ``unknown``, ``package_manager`` for lock
files and large folders that commands filled, which no other count includes, and ``ai_external``): ``lines``,
``bytes`` (each line with its line ending) and ``files`` (plus ``mixed`` for a
file with several authors). ``not_attributed`` lists the files that have no
line ranges, ``{"path", "bytes", "reason": "binary"|"too_large", "creator"}``,
the creator taken from the recipe's ``output_files`` (their bytes and files
count under it): ``package_manager`` for a lock file or a file of such a folder, ``unknown`` for a file
the run found in its workspace and did not write (``seeded`` in
``output_files``). ``churn`` is what this run changed since it started (after its
seed): lines ``added`` per new author, lines ``removed_from`` per old author,
and ``files_added``, ``files_deleted`` and ``files_modified``. A file entry
carries ``moved_from`` when its lines were carried over from another path. Then
the run's ledger: ``run`` (a copy of the recipe's run section, see
:ref:`spec-driven-run-record`) and ``usage`` (the recipe's ``usage``), both
redacted as the recipe is. The
recipe describes the latest run only, so these records are where each earlier
run's tokens, cost, models, mode, base run and outcome stay, also when several
runs go out in one push or one download; no record is ever removed.
``.agent-trace/index.json`` lists the folder's records as ``{"run_id",
"timestamp", "file"}``, oldest first, so a reader finds every run without
opening each record.
The ``done`` event carries the AI-written share (``aiShare``): AI lines overall
and for this run, and per file.

Attribution compares files, it does not replay edits: whenever a generator
writes a file, its lines are recorded (as short hashes) in
``.besser_attribution.json``; at packaging time every line that differs from
that record goes to the LLM, except the lines a harness step or a package
manager wrote. A line keeps its contributor however often the
file was edited, as long as the line itself is unchanged. The record holds
hashes only, never content, and goes into the GitHub push and the download ZIP
beside the recipe, so a continue-from-GitHub run can tell a person's edits from
the AI's. Binary files
and files over 2 MB are not attributed by line (see ``not_attributed``).
A file that reappears at another path with the same content (a move or rename,
by the agent or by hand between runs) keeps its lines' contributors. On a seed,
a changed line whose range in an earlier record of ``.agent-trace/`` still has
the same ``content_hash`` at the same lines keeps that record's author, the
newest record first: agent output that came back through a hand push stays the
agent's even when the state lost the file.

The state file, as delivered, is anchored to the tree it describes:
``run_id`` (the run that wrote it), ``base_commit_sha`` (the commit a GitHub
push parented it on; ``null`` in a download), ``files_sha256`` (``path ->``
sha256 of the whole file) and ``line_hash`` (the scheme of the per-line hashes:
sha256 of the UTF-8 line without its line ending, first 12 hex digits). A
reader can tell which files changed after it without BESSER. In files longer than 5,000 lines only
the unchanged lines at the start and the end keep their contributor: a change
in the middle gives every line from the first change to the last one to the
new contributor (a full line diff of such files is too slow).

When attribution cannot be trusted (the state file is unreadable, a
generator's update failed, or a command changed the state or its start state,
which the harness seals: ``reason`` is then ``a run record was changed outside
BESSER: <file>``), the run ships without a record and without
``.besser_attribution.json``, rather than with a record that credits someone
else's lines to the AI; the next run on that code then starts from
``unknown``. The run section's ``attribution`` says how it went:
``{"status": "ok"|"reset_unknown"|"untrusted_state"|"failed", "reason",
"previous_state_run_id"}``: ``reset_unknown`` for a seed with no state
(``reason`` says when the base run's own attribution failed), ``untrusted_state``
for one it could not trust. The record carries no ``vcs`` revision:
it is part of the commit it would have to name. Older traces in the repository
are kept, and their ranges refer to the revision they were written for.

.. _spec-driven-trace-view:

The run's trace in the editor
-----------------------------

The editor's run card shows what a run did, from data the run already records,
both while it runs and afterwards (see :doc:`../web_editor`):

- **Steps.** Each phase row lists its tool calls (files read, written, edited,
  commands run) and how long the phase took, how many LLM turns it used and,
  once the run has ended, its estimated cost. The figures come from the run
  totals each ``phase`` event carries at its start (see :doc:`api`).
  ``validate`` starts with Phase 3, so a long first check (``npm``, ``tsc``)
  counts as validation, not as customization.
- **Findings and repairs.** The ``validate`` row reads as check, fix attempt,
  re-check: the blockers each check found (from the ``findings`` events),
  the tool calls of the fix attempt that followed, and on each re-check which
  blockers were fixed, which still fail and which are new. When a run goes
  back to a better earlier tree, the last round says so and lists what the
  delivered app still has. A repair reply is not shown as it is written and
  can take minutes, so each later turn of a fix attempt is
  announced first with a ``step`` (``"Fix attempt 1: waiting for the model's
  repair reply (fix turn 2)"``); the first turn keeps the attempt's own
  ``"fixing N blockers"`` step, and a retry inside the same turn adds none.
- **Who wrote which lines.** *View files* reads the run's Agent Trace record
  (see :ref:`spec-driven-agent-trace`) from the ZIP and marks each line as
  written by the AI, from a BESSER generator, edited by a person between runs,
  or unattributed, with per-file counts and the AI share of all lines. Each
  range's ``content_hash`` is checked: a file that no longer matches its record
  shows no attribution rather than a wrong one. The record is written when the
  run is packaged, so this view exists once the run has finished.

Everything except the files comes from the run's events, which are stored as
they are sent (see :ref:`spec-driven-durable-runs`): a page reloaded during a
run replays them and shows the same timeline. The files come from the download,
so *View files* works while the server keeps it.

.. _spec-driven-run-record:

The run record
--------------

Packaging adds a ``run`` section to the run's ``.besser_recipe.json``, so a
downloaded folder or a pushed repository says what kind of run produced it. Its
keys, always in this order:

- ``mode`` (``generate`` or ``modify``) and ``mode_reason``: ``fresh project``,
  ``edit of a previous result``, ``previous result expired, rebuilt from
  scratch``, ``previous result could not be copied, rebuilt from scratch`` or
  ``resumed``; ``base_run_id`` when the request named a previous run.
- ``target`` (the selector's kind: ``web_app``, ``backend`` or ``other``, or
  ``null``), ``target_decided_by`` (``selector``, ``approved plan`` or ``not
  decided``), ``frontend_requested`` (whether the run had to ship a web
  frontend, from the target or, without one, from the request's wording),
  ``generator`` (the Phase 1 scaffold's tool, ``generate_fastapi_backend``) and
  ``generator_id`` (its id in ``besser/generators/registry.py``, ``backend``).
  ``target`` is the kind of app requested, not the scaffold's: a ``web_app``
  target can start from a backend scaffold whose frontend the LLM then writes.
- ``generators``: each generator call that succeeded, as ``{"tool",
  "generator_id", "options", "turn"}``; ``options`` are the arguments it was
  called with, as the tool log records them (redacted, each value at most 500
  characters), and turn 0 is the Phase 1 scaffold, run with its defaults.
  ``BESSER_GENERATION.md`` lists the same calls under ``generator_calls``.
- ``input_diagrams``: the diagrams the run read its models from, as
  ``{"diagram_type", "diagram_id", "title", "sha256"}``; ``sha256`` is
  ``sha256:<hex>`` of the diagram's ``model`` JSON with its credentials
  redacted, sorted keys, no whitespace and UTF-8, so it can be matched against
  ``buml/diagrams.json``, which stores the diagram redacted.
  A GUI diagram that names no class diagram and binds its screens, by element
  id, only to another class diagram than the one the run reads is left out of
  the run (and so of this list). The run card shows it as a warning, which
  is also in ``warnings`` and a *Left out* line of ``BESSER_GENERATION.md``;
  it does not make the run unverified. The
  project's agent diagram is then part of the app only when the run targets
  the agent, as next to a GUI whose screens use no agent.
  A run reads no Component, Deployment, Knowledge Graph or User diagram. When
  the project holds a drawn one, the preview's ``notes`` name the type, and the
  run shows and records it the same way as a GUI left out. The Component diagram
  a run planned (``plannedBy``) is not named.
- ``app_name``: ``{"name", "source"}``, the name the generators gave the app.
  ``source`` is ``project`` (the project's name), ``model`` (the domain model's,
  when the project keeps the editor's default ``New_Project``) or ``default``
  (``Generated app``, when both are editor defaults such as ``Class_Diagram_3``).
- ``key_tier`` (``own key``, ``free`` or ``sponsored``, never the key),
  ``payer`` (who the estimated cost falls on: ``user`` for the user's own key,
  ``org`` for the keyless tiers, ``user and org`` when a run's two models are
  paid by both, ``none`` when the estimate is 0) and
  ``models``: the public model labels of the models that served a call (the
  name the provider reported for it, else the model billed), in the
  order they first did, by the rule the recipe's ``llm_model`` follows:
  ``vendor/model`` for anthropic, openai, mistral and nebius; ``<route>/<model>``
  for any other route (``free``, ``sponsored``, ``pia``, a gateway, ``local``)
  when the server already shows that model for it (the key dialog's model list
  in the model catalog, or a free-tier choice of ``/spec-driven/config``; an
  aggregator's spelling such as ``vendor/m:free`` maps to the listed one), else
  the bare route name. The bare route name stays beside a named model: it stands
  for a model the route does not show.
- ``limits`` (``time_seconds``, ``cost_usd``, ``turns``: the turns after
  which the loop stops, four times the request's ``max_turns``, and
  ``tool_calls``: the run's work budget in tool calls, the same number),
  ``stopped_by
  (``finished``, ``time limit``, ``cost limit``, ``turn limit``, ``provider
  error``, ``internal error``, ``cancelled``, ``repeated edits did not land``,
  ``output limit``, ``context window``, ``harness unavailable``, ``handed off to validation`` or
  ``finished early at the user's request``), ``stop_message`` (the run card's
  sentence for that ending, without its variable parts), ``outcome`` and
  ``outcome_before_no_change`` (see ``changed_files``). ``not_done`` lists, for a
  run finished early at the user's request (see :ref:`Finish now <spec-driven-finish-now>`),
  the checklist items neither done nor dropped as ``{id, text}`` (at most 20);
  ``null`` on any other run. Such a run's ``outcome`` is never ``completed`` while
  one of them is left.
  ``turn limit`` means the customization loop made every tool call of the
  budget (auto-fix off, so no share was kept) or reached the runaway guard on
  turns; ``time limit`` and ``cost limit`` mean the cap itself, never only
  Phase 2's share of it; ``output limit`` means the model's replies were cut off at its output limit
  more often than the four recoveries a run allows; ``context window`` means the next
  customization request did not fit the model's context window: not sent because the known
  window cannot hold it, or refused by the provider as too long when the one recovery
  that shortens its history was refused too or had nothing to shorten (a cut-short run,
  never a provider error); ``harness unavailable`` means
  three tool calls in a row were refused because the server could not run them (its
  shell sandbox or a required toolchain is missing), and its ``outcome`` is ``failed``,
  like ``provider error`` and ``internal error``. A handoff stays ``handed off
  to validation`` while a checklist item is still open or blocked after
  validation, and its ``outcome`` is then never ``completed``. A run whose
  customization was skipped because the scaffold already covered the request
  ended ``finished``.
- ``warnings``: the warnings shown to the user during the run (at most eight),
  each as a fixed sentence. A warning whose text can quote an error is left out.
- ``duration_seconds``, ``phase_seconds`` (``select``, ``generate``, ``plan``,
  ``customise``, ``validate``; ``validate`` starts with Phase 3 and includes its
  fix loop) and ``estimated_cost_usd``.
- ``phase_usage``: what each of those phases spent, from the usage counters when
  the run's event stream announced it to the next phase's: ``api_calls``,
  ``input_tokens``, ``output_tokens``, ``cache_creation_tokens``,
  ``cache_read_tokens`` (the ``usage`` names) and ``estimated_cost_usd``, all
  models together (the requirement judge's calls on the planning model are in
  ``validate``). A resumed run counts its own phases only: the seeded cost is in
  none of them.
- ``counts``: ``turns``, ``tool_calls``, ``files_written``, ``files_edited``,
  ``blockers`` (the unresolved blockers the run left, also when a limit or a
  cancel cut it short; the end log line carries the same count) and
  ``not_confirmed`` (findings that are not confirmed, see
  :ref:`spec-driven-not-confirmed`; never blockers; a dependency install the
  agent left undone counts here, not in ``blockers``). A finished run whose only
  findings are not confirmed ends ``completed``, and its ``stop_message`` says how
  many could not be confirmed.
- ``changed_files``: the files whose content differs from what the run started
  from (added, deleted or modified), from the Agent Trace record's ``churn``, not
  from the tool calls; ``null`` when the run has no record. A run that would end
  ``completed`` or ``completed_unverified`` with 0 changed files ends
  ``no_change`` instead: its ``stop_message`` starts ``The run changed no file``,
  ``outcome_before_no_change`` keeps the outcome it would otherwise have (``null``
  for any other outcome), and ``BESSER_GENERATION.md`` says the verification is of
  the app as it was when the run started, and still says what was not verified.
  A file attribution leaves out (binary or too large) has no lines to compare: it
  counts when its bytes differ from the run's start (added, changed or deleted),
  whoever the recipe says wrote it.
- ``not_verified``: each class of checks that left no evidence on the delivered
  app, as ``{"check", "reason", "configured_off"}`` with a fixed reason:
  ``requirements`` (not checked against the request), ``runtime`` (never
  started), ``records`` (no record could be created through the API) or
  ``build`` (the frontend was never built; a Node program that draws no screens, such as
  an Express server, has none, and only its uncompiled TypeScript is listed). ``configured_off`` is true when the
  server has that check switched off; such an entry is a property of the server
  and changes neither the outcome nor the ``stop_message``. Compiled sources that
  nothing on the server compiled (a language it has no compiler for, such as Dart,
  or a project whose dependencies its compiler cannot see) are one such ``build`` entry, for
  example ``nothing on this server compiled its Dart code``; their finding also counts
  in the done event's ``notConfirmedCount``, and ``build`` is in its ``checksOff``. ``runtime`` with the
  reason ``no check can start this kind of backend`` (a server no check starts, see
  :ref:`spec-driven-not-verified`), or ``no check can run this kind of program`` (a
  command-line tool or another program), is a limit of the kind of program, not a
  server setting: it carries ``"kind_limit": true`` and ``configured_off`` false. The
  outcome stays as it is, and a run with nothing else to say gets the ``stop_message`` ``The app
  was generated, but its runtime could not be checked: no check can start this
  kind of backend.`` A finished run with
  another entry and no blocker ends ``completed_unverified``, and its
  ``stop_message`` names them: ``The app was generated, but it was not checked
  against your request (too little time was left).`` ``records`` with the reason
  ``no check creates records in this kind of backend`` (a Django project that passed
  the Django startup check) has ``configured_off`` true and changes neither.
- ``workflows_run``: the API workflows that ran against the app (passed or
  failed), a modify run's replayed ones that passed included. 0 means no requirement was confirmed by running the app; the outcome
  does not count it (see :ref:`spec-driven-not-verified`), and
  ``BESSER_GENERATION.md`` then has a *Not run* line.
- ``lines``: the lines of the delivered files by author, as in the run's Agent
  Trace record: ``total``, ``generator``, ``ai``, ``human``, ``unknown``,
  ``package_manager``, ``ai_external``, and ``ai_this_run`` (the part of ``ai``
  this run wrote). ``null`` when the run has
  no Agent Trace record.
- ``attribution``: how line attribution went (see :ref:`spec-driven-agent-trace`).
- ``besser_version``, ``besser_build``, ``request_chars`` and ``request_sha256``
  (``sha256:<hex>`` of the request; the request itself is ``instructions``).
- ``run_id``; ``started_at`` and ``ended_at``, the run's wall-clock start and
  packaging time in UTC (ISO 8601; a commit's date is when it was pushed); and
  ``seed_source``, what a modify run was seeded from: ``{"kind", "run_id",
  "commit_sha"}`` with ``kind`` ``workspace`` (the base run's kept workspace),
  ``download`` (its download, once the workspace was gone) or ``github`` (a
  GitHub import, whose run id is minted at import and has no record of its own;
  ``commit_sha`` is the imported commit). ``null`` for a run not seeded.
- ``excluded_from_delivery``: what the download and a GitHub push leave out by
  name (dependency and build folders, caches such as ``.ruff_cache`` and
  ``.mypy_cache``, ``.coverage``, databases, logs, archives), as
  ``{"paths", "count"}``: folders end in ``/``, at most 50 paths are listed and
  ``count`` has them all. A build folder is
  listed although a file the app opens there is delivered, but not when it holds the
  project's own source alone. The recipe's ``built_left_out`` lists the
  built files there that a README names and no delivered file is a copy of (absent when there is none). Files the app wrote while it was test-run are listed
  apart, in the recipe's ``runtime_files_removed``.

The section is built from the run's own counters, never from a recipe on disk: a
modify run that fails before writing its recipe still has the seeded base's,
so packaging also replaces the recipe's ``usage`` with this run's. The recipe's
``record_run_id`` names the run that wrote its other top-level fields
(``instructions``, ``history``, ``tool_calls``, ``llm_model``): this run's id, or
the base run's when this run failed before writing its own. A resumed run's
``usage`` has ``seeded_cost_usd``: the cost of the attempts before the resume,
which ``estimated_cost_usd`` includes and the token counts do not.

The recipe's ``open_items`` follows what each run left open across runs. Each
entry is ``{"id", "kind", "state", "what", "first_seen_run", "last_seen_run"}``:
``id`` is ``oi-`` and 12 hex digits of the sha256 of its kind and text, so the same
item keeps its id from run to run; ``kind`` is the verification report's
(``requirement``, ``check``, ``api_workflow``); ``state`` is ``not_met``,
``failed`` or ``not_confirmed`` (the report's checked-and-not-met, ran-and-failed
and not-confirmed items, uncapped), ``blocker`` (a blocker the report lists no item
for), ``dropped`` or ``closed``. A modify run carries its seed's entries on: one it no longer
has is ``closed`` with ``closed_in_run``, unless it names a checklist item this
run dropped: then it is ``dropped`` with that item's ``reason``, since nothing did
or checked it. One that comes back is open again and keeps its ``first_seen_run``.
Open entries come first, then the ones dropped or closed by this run, then older
dropped and closed ones, at most 100 in all, each ``what`` at most 200
characters. ``BESSER_GENERATION.md`` and ``AGENTS.md`` still list each run's own.

The recipe's ``secret_findings`` is the number of secrets packaging redacted or
removed; ``secret_findings_detail`` says where and what kind, never the values:
``{"count", "removed_files", "redacted_files", "kinds", "recipe_redactions"}``.
``kinds`` names each kind found (``env_file`` for a removed ``.env``,
``own_api_key``, ``env_assignment``, ``provider_token``, ``private_key``,
``database_password``, or a gitleaks rule id), and ``recipe_redactions`` counts
what was redacted in the recipe itself, which is redacted as the last step
before it is written: the user's key, the server's tokens and token-shaped
values, but not the ``.env`` name rule, so a request line such as
``PASSWORD_MIN_LENGTH=8`` stays as it was. The run workspace's absolute path
never appears in the recipe: paths under it are written relative to it.

The recipe's ``usage`` also says how its cost was reached. ``token_basis``:
``input_tokens`` excludes cache reads (``cache_read_tokens``) and cache writes
(``cache_creation_tokens``), and ``total_tokens`` is the sum of the four.
``cost_kind`` is ``estimate`` (tokens times the rates below). ``pricing`` is the
rate of ``model``: ``input``, ``output``, ``cache_write`` and ``cache_read`` in
``currency`` (``USD``) per ``per_tokens`` (1,000,000) tokens, and ``source``:
``route_prices`` (the gateway's rate in the model catalog), ``free_local`` ($0),
``catalog`` (a rate the deployment's catalog sets), ``published`` (the vendored
public price table), ``builtin_table`` or ``default`` (the gpt-4o rate of a
model nobody priced). ``table_sha256`` names the version of the table the rate
was read from: the vendored table, the catalog's rates, or the built-in table
(for ``builtin_table`` and ``default``); a ``free_local`` rate has none.
``route_kind`` says who pays for the route the rate was priced for: ``vendor``,
``server_paid_gateway`` (only a ``:free`` / ``-free`` id is $0 there) or
``self_hosted`` (see :doc:`models`). Only when they apply:
``by_model``, when another model was billed (a fallback, a per-call planning
model or the run's second model, whose entry also names its ``provider`` and
ends in ``(second model)`` when both have the same name), with each model's ``api_calls``, token counts, ``pricing`` and
``estimated_cost_usd`` (their costs plus ``seeded_cost_usd`` give the run's
``estimated_cost_usd``); ``model_hops``, each fallback switch as ``{"model",
"reason", "from_api_call", "seconds"}`` (``seconds``: how long the call spent on
the model it left) with ``reason`` ``quota_exhausted``,
``key_rejected`` or ``unavailable``, plus a ``skipped_same_gateway_quota``
entry for each chain model passed over without a request because its gateway
account's plan was spent, and a ``skipped_known_quota`` or
``skipped_known_unavailable`` entry for each model (the run's first included)
passed over because an earlier run of the same process found it spent or
down (see :ref:`memory across runs <spec-driven-route-memory>`); and ``provider_reported_cost_usd`` with
``provider_reported_api_calls``, the sum of the costs the provider's responses
carried (an aggregator's ``usage.cost``); ``estimated_token_api_calls``,
the calls the endpoint reported no usage for, whose tokens were guessed from
the characters sent and received; and ``reasoning_chars`` with
``reasoning_api_calls``, the characters of reasoning text the replies carried
(an OpenAI-compatible ``reasoning_content`` or ``reasoning`` field, an
Anthropic ``thinking`` block) and the calls whose reply carried any. They say
whether a route returns its reasoning at all; its tokens are already in
``output_tokens``. A run with a second model (:ref:`spec-driven-two-models`) also
has ``simple_llm`` in its recipe: ``provider``, ``model``, ``key_refused``, and
``steps_done_by_first_model``, each step the second model did not do with the
``reason``. Model names in ``usage`` follow the
``models`` rule above; per-model entries that share a label are summed. The section
holds fixed values and fixed sentences only, never an error's text, so it holds
no key, no user e-mail, no server path and no host name. ``BESSER_GENERATION.md`` shows
its mode, end and model in the *This run* section.

A repository can hold three usage records whose input tokens are counted on
different bases, so they cannot be added or compared as they are:

- A run's ``usage`` (the recipe, and the copy in its Agent Trace record):
  ``input_tokens`` excludes cache reads and cache writes, which are
  ``cache_read_tokens`` and ``cache_creation_tokens``, as ``token_basis`` says.
- The modeling assistant's usage, which the editor keeps in
  ``buml/diagrams.json`` as ``project.assistantUsage`` (one total per copy of
  the project, summed from each turn's ``llmUsage``): ``inputTokens`` includes
  the cache reads, and ``cachedTokens`` is the part of ``inputTokens`` read from
  a prompt cache. It has no ``token_basis`` field.
- The run trace (``.besser_trace_model.json``, only with traceability on): an
  LLM ``ToolCall``'s ``input_tokens`` is every token the call read, fresh input
  plus cache reads and cache writes.

To put them on one basis, use ``input_tokens + cache_read_tokens`` for a run, or
``inputTokens - cachedTokens`` for the assistant; a run trace call's
``input_tokens`` matches a run's ``input_tokens + cache_read_tokens +
cache_creation_tokens``.

The worker logs one line when a run starts and one when it ends, with the same
names: ``spec-driven run start run_id=... mode=... base_run_id=... key_tier=...
model=... generator=...`` (``generator=auto`` unless the request bound one; the
target is decided later) and ``spec-driven run end run_id=... outcome=...
duration_seconds=... blockers=... not_confirmed=... not_verified=... checks_off=... estimated_cost_usd=...
input_tokens=...
output_tokens=... cache_creation_tokens=... cache_read_tokens=... lines_total=...
lines_generator=... lines_ai=... lines_human=... lines_unknown=...
lines_ai_this_run=... archive_written=...``: the token counts under the recipe's
``usage`` names, the line counts as in ``lines``, and ``-`` for a value the run
does not have (``not_verified`` and ``checks_off`` list classes, comma-separated).
``outcome`` is ``completed``, ``completed_unverified``, ``completed_with_blockers``, ``no_change``,
``cancelled``, ``budget_stop`` or ``failed``. The ``done`` event carries the same ``outcome``, except
that a ``no_change`` run's is the outcome it would otherwise have (its ``changedFileCount`` is 0);
the run's stored status and its telemetry ``run_summary`` derive from it. Neither line carries the request or the key.
The runner derives all of these from one record the engine builds when the run returns,
``RunOutcome`` (``besser/spec_driven_agent/outcome.py``, from ``LLMOrchestrator.run_outcome()``):
why Phase 2 stopped (``StopReason``, a closed set of ten values; a value outside it fails the run
instead of reading ``completed``), whether it ended cleanly, why Phase 3 ended and whether it was
interrupted, the final findings and the gaps. The run log's ``run_end`` record carries the turns,
the estimated cost and the number of findings, and, for a fresh or a resumed run, the number of
unresolved blockers.
They are written by the ``besser.spec_driven.runs`` logger, which the backend
gives a handler of its own at startup: its other ``INFO`` records have none.

.. _spec-driven-recipe-size:

The recipe's size
-----------------

Packaging reads ``.besser_recipe.json`` back from the run's workspace and sends
it in the ``done`` event, so it refuses one over 256 KiB: the run's own tools can
write to the workspace, and a planted or runaway file is not read into memory.
A run's recipe grows with the work it did (every tool call and API workflow), so
the orchestrator keeps it under 128 KiB when it writes it, which leaves room for
the sections packaging adds. A recipe within that budget is written in full.
Over it, these cuts apply in order until it fits:

1. Each tool call's ``input`` keeps its ``path`` and values of at most 80
   characters that are not lists or objects. The trace holds every call with its
   input as the recipe recorded it, and ``.besser_tool_inputs.jsonl`` the whole
   input of every write tool.
2. API workflows lose their request and response bodies (``json``, ``text``);
   methods, paths, statuses and failures stay.
3. ``tool_calls`` keeps only the last call of each file-changing tool
   (``write_file``, ``modify_file``, ``replace_file_lines``, ``delete_file``) on
   each file, so the files the run changed are all still listed.
4. Each API workflow keeps its id, each request's method and path, and its
   status.

The workflow definitions are not lost to these cuts: every run also writes its
retained workflows, whole and with their last status (only when that run was on
the delivered tree; otherwise without one, so it is not replayed), to
``.besser_api_workflows.json`` (at most ten, and at most 128 KiB: a workflow that
does not fit is left out whole, with a warning). It travels with the app like the
recipe, and a modify run reads it back (a file over the bound, or one holding an
invalid definition, is ignored). Every Phase 3 check and re-check of a modify
run (not ``validate_app``) runs each workflow that passed on the previous version
once on the tree it checks, unless the run kept one under the same id; a tree
already checked, or one restored, is not run again. Each is also run once at the
start of the run on the previous version's own tree, before the run changes it
(a resume keeps that result): one that fails there now too, at an earlier
request than on the checked tree or at the same one the same way, depends on
more than the code (a date it holds that is no longer today, say), and is no
regression of this run; it counts as evidence of
nothing and is kept for the next run. One that fails now is a
blocker, ``regression: api scenario <id> passed on the previous version and fails
now: ...``, with its failure, its requests (header values hidden) and what to do: the fix attempts work
on it like any blocker, and an attempt that breaks such a workflow is not kept.
If the request meant that change, the agent runs the corrected workflow with
``test_api`` under the same ``scenario_id`` and a ``correction_reason``, which
replaces it. Until the run runs or retires one under its id, a workflow of the
previous version is one of ``test_api``'s own: ``list`` shows it
(``previous_version``), ``get`` returns its requests and its latest replay
report, ``run`` with its id alone replays it (it stays the previous version's
workflow, so one that still fails is still a regression), a changed definition needs a
``correction_reason`` (and keeps the requests that passed in that replay), and
``retire`` stops its replay. A replacement does not count against the ten
workflows a run keeps. One the repair
does not remove ends the run ``completed_with_blockers``. When Phase 3 did not
check the delivered tree (it was skipped), the workflows are run on it after
Phase 3, with the same result.

**The records that exist.** An attribute or link that an edit request adds to a
class of the model is optional, unless the user says that every record must have
it: the records of the user have no value for it, and an app that requires one
does not start on their database
(:ref:`backend-database-after-a-model-change`). When the user does say so, the
run lists it, for example ``Loan.dueDate is required: the app does not start on
saved records without a value for it, until it has a default value or is
optional``, and the agent says it in its last message.
When the run changed the database models, its checks also start the edited app on
a database that one of the workflows above filled with the previous version, and
list the records it created. An app that does not start there, or answers with a
server error, is a blocker: ``regression: the app does not work with the records
that its previous version saved: ...``. A decision the app leaves to the user,
such as a new name for an attribute, is a warning (``saved records: ...``), and
so is an app that an earlier version of BESSER generated and that does not change
its database. This needs a workflow that passed on the
previous version and creates a record; it is left out for what the user wants in
every record, and in a resumed run.

One that passes on the delivered tree and created a record it read back settles a
create the startup check could not try on that route, as a workflow of the run does.
One whose first failing request is about what this run's request removed or
renamed is instead retired by the request (``api_scenarios_retired`` with
``retired_by: request``) and left out of the report: a class the model change
removed or renamed named in its path; an attribute or association end it removed
or renamed in its body, or in an expected field (``x_id`` names the end ``x``), and
a literal it removed as a value, on a path naming a class that holds it (its class
or a subclass, for a literal a class with an attribute of its enumeration); an
attribute of an association class also on its link routes (a path naming its
association's ends or their classes, e.g. ``POST /event/{id}/attendees/{id}/``),
in the body at any depth, unless a class the path names has an attribute of that
name; or a file
the run removed that a requirement the request replaces cited, or that a checklist
item of this run deleted with ``delete_file`` and then closed, named in its path
(an item that only names the file does not retire it).
One whose first failing request leaves out an attribute the model change added as
required, or made required (not optional, no default), is retired the same way when
that request is a write expected to succeed, on a path naming a class that holds
the attribute (its class or a subclass; for an association class, its association's
ends or their classes, the link routes), and the app refused it with 400 or 422
naming the attribute: for example a link of an attendee to an event without the
``ticketType`` the model change added to the association class ``Registration``.
None is run when the delivered tree's backend does not start (that is reported on
its own, also when the previous version already had that failure), and none after
a cancel or once the checks are out of time (asked before each one); those not run
are kept for the next run. One whose
backend folder the delivered tree no longer has is dropped, with a log line.
Those that pass, that no check could run (the backend did not boot, or the
probe found nothing to start), or that fail on the previous version too, are
written again for the next run; one that
failed is not. One saved without a status (its last pass was on an earlier tree
of its run) is not replayed and is written again as it is.

``tool_calls_count`` and every other total stay true, and nothing a later reader
uses is cut: the model, ``output_files``, ``generator_used``, ``target``,
``validation_issues``, ``requirements``, ``tasks``, ``history`` and the
acceptance matrix. A cut recipe has a ``recipe_shortened`` section,
``{bytes_before, budget_bytes, tool_call_inputs_cut, api_bodies_cut,
tool_calls_dropped, api_workflows_cut}``, and the cut is logged as a warning.
The history keeps the last ten runs, each with at most 300 characters of its
request and 20 files; entries read from an earlier recipe are cut the same way.

Packaging builds the ``verification`` report from the recipe the orchestrator
wrote in this run. When the run ended before writing one, it reads the file;
a file it cannot read (over the limit, or not a JSON object) is left as it is,
and the report says the run's record could not be read rather than reporting
nothing to verify.
