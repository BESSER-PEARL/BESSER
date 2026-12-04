# Spec-Driven Agent engineering record

One record for the maintainer and for coding agents resuming the harness work. Two passes, December 2026: an earlier review of the public default branches, and the pass of 3-4 December 2026 on upstream `development`. Paths are relative to the named repository; symbols are cited by name because line numbers drift. "Scripted" or "offline" means the real orchestrator, executor and validators driven by recorded SDK responses; "live" means a real provider endpoint. "Linux" means the local verification image described under Measured results. Live runs (one provider) are recorded under Evaluation tooling.

| Source | Revision | Role |
| --- | --- | --- |
| BESSER-PEARL/BESSER `development` | `89363f9c30c95b34d5b51638a2a94fba5ff809a4` | This pass. 61 commits past the earlier reviewed `master` `831853dd8b6b7372f485e1ee3d185ba5509978b6`, 50 of them touching the agent |
| BESSER-PEARL/modeling-agent | `f22d28d38484475d97cf9d00a69a77720bcf0b44` | Conversational model creation and generation handoff. Unchanged since the earlier pass |
| BESSER-PEARL/BESSER-Agentic-Framework | `1d593da4d34a85fd42d67d53691166ab44583e8c` | Framework source at 4.6.1. Modeling Agent tests use its declared 4.5.3. Unchanged |
| BESSER-PEARL/BESSER-Web-Modeling-Editor | pin `f32bb7ff46db62b6e4a5e47ff618dd292eb686f7`; default branch `556eed0a1528d7ce20eb7fdf1106c8635ae78ee2` | Core submodule pin, unchanged. Editor work of this pass is on the pin |

**State of the work.** The hardening pass is committed locally on the worktree branch `arm/agent-harness` as `7ae04e1d6` (core) and `271e7e66e` (submodule pointer to the local editor commit `b4107fdb`); nothing is pushed and no pull request is open. The step-up tickets of 4 December 2026 (below) are uncommitted on top. The earlier pass's core patch (32 files) and editor patch (11 files) applied cleanly to `89363f9c` and to the pin; this pass's changes sit on top. Development ran on macOS without bubblewrap or a JDK. A frozen snapshot of the final tree was then run in a local Linux image with bubblewrap, a JDK, Node and Chromium, which exercised the sandbox code paths the Mac skips. That image ran as a privileged local container: it verifies the bubblewrap code paths, not a production deployment's isolation.

## Follow one request

1. The editor's `features/assistant/services/AssistantClient.ts` sends the message and workspace context over a WebSocket. BAF's `baf/platforms/websocket/websocket_platform.py` resolves a session; `baf/core/session.py` owns the event queue and state transitions. Modeling Agent's `src/protocol/adapters.py` normalizes the envelope, `src/orchestrator/request_planner.py` resolves diagram prerequisites and `src/execution/planning.py` executes compatible model operations in groups. Handlers return structured actions the editor applies. `src/memory/conversation_memory.py` keeps recent turns and can compress older ones.
2. A plain generation action uses the registry-backed deterministic generator. A smart generation action goes through the editor's `features/spec-driven/hooks/useSpecDrivenTrigger.ts` to core's `backend/routers/spec_driven_router.py`, which validates the request and reserves capacity. `backend/services/spec_driven/model_assembly.py` converts diagrams to B-UML and records conversion findings. Backend paths are under `besser/utilities/web_modeling_editor`.
3. `services/spec_driven/runner.py` builds the provider and orchestrator on a per-run workspace. `pipeline/orchestrator.py` selects a scaffold, invokes the generator from `besser/generators/registry.py`, inventories and checks its output. `planning/gap_analyzer.py` returns `None` (analysis failed), `[]` (scaffold sufficient) or a checklist.
4. The customization loop sends stable instructions, project context and the applicable tools, pairs every native tool call with a result, and records timing, status and provenance. Every model request passes one pre-send fit (`agent/compaction.py::fitted_output`, via `LLMOrchestrator._send_fitted`). A modify run seeds prior work and can merge regenerated files with existing edits.
5. `pipeline/phase3_repair.py` scores findings, snapshots the tree, rechecks repairs and can restore the better tree. Validation checks syntax, imports, contracts, builds and runtime behavior as applicable; API scenarios boot the generated service in a disposable copy. `state/agent_trace.py` keeps line-level attribution through packaging.
6. The runner bridges worker callbacks into typed SSE frames (`sse_events.py`). `run_manager.py` stores redacted frames with sequence numbers in SQLite and handles replay, disconnection and interruption. Resuming execution also needs a matching workspace checkpoint and request; the stored events alone cannot reproduce a workspace.

## Capability assessment

| Classification at `89363f9c` + both patches | Evidence and consequence |
| --- | --- |
| Implemented | Native Anthropic and OpenAI tool/stream adapters, cached prefixes, catalog pricing, retries and routing in `providers/llm_client.py`, `providers/model_settings.py`, `besser/llm/retry.py`. Provider coverage is in the table below |
| Implemented | Tool inputs have JSON schemas, schema-guided coercion, typed outcomes and model-availability checks (`_TOOL_MODEL_REQUIREMENTS`). Same-path writes, shell calls, generators and workspace-wide search/list have scheduling barriers |
| Implemented, extended this pass | `agent/compaction.py`, `history_eviction.py`, `prompt_builder.py` keep the request in instructions, bound history and keep call/result pairs valid. This pass adds the pre-send fit, window-sized tool results and repair overflow recovery (below). Before it, the output reservation was never fitted to a known window, so on a small-window model every request could be rejected and reported as a generic provider error |
| Implemented, extended this pass | Cancellation and the work-time cap stop every LLM call: a stream being read, a request waiting for headers and a non-streaming body (`_StreamGuard`, `_guarded_request`). DNS/TCP connect is the exception (below) |
| Implemented | `state/checkpoint.py`, trace JSONL and SQLite have distinct purposes; checkpointing is at turn boundaries and atomic (temp file + `os.replace`). A crash between an external effect and checkpoint persistence still needs reconciliation |
| Implemented, extended this pass | Runtime checks verify supported stacks better than static checks. Unsupported toolchains, unexecuted requirements and missing dependencies still leave partial evidence, reported as gaps, `notConfirmedCount` and `checksOff` |
| Deployment-dependent | Filesystem guards, sanitized subprocess environments, budgeted subprocesses, protected run records and redaction run in the application. Bubblewrap provides mount, process and network namespaces on Linux workers. Code paths verified on Linux with bubblewrap 0.8.0 in a privileged local container; a production deployment's isolation is not verified |
| Policy, documented not changed | No run-scoped route checks identity (next section) |
| Missing, high value | A two-identity end-to-end lifecycle fixture across editor, modeling service and worker. Live provider measurements of cost and success |
| Missing, low priority | Generic MCP client inside the worker, repository-wide symbol ranking, transactional multi-file patches. Not needed for the measured tasks |
| Intentionally unnecessary | A second execution engine, a vector store, a generic autonomous shell, a worker swarm |

## Access policy as implemented

Possession of the run id is the only authority for every run-scoped operation. The id is `uuid.uuid4().hex` (122 random bits), assigned in `spec_driven_router.py` and in `github_sync.py` for imported runs. No route checks the caller's identity against the run.

| Operation | Route | Where the id travels |
| --- | --- | --- |
| Status, replay (JSON and SSE) | `GET /spec-driven/runs/{run_id}`, `/events.json`, `/events` | URL path |
| Resume, cancel, download | `POST /spec-driven/resume/{run_id}`, `POST /spec-driven/cancel/{run_id}`, `GET /spec-driven/download/{run_id}` | URL path |
| Modify seed, preview | `POST /spec-driven/generate`, `POST /spec-driven/preview` | JSON body, `base_run_id` |
| Push to GitHub | `POST /spec-driven/push-to-github` | JSON body, `run_id`. A GitHub session supplies the push token, not authority over the run |

Ids in URL paths can reach proxy and access logs. An `Idempotency-Key` replay is bound to the request and its credentials (below); on the keyless free tier the credential part is empty, so the binding is the request body alone.

## Providers on this path

| Provider | Transport in `create_llm_client` | Status |
| --- | --- | --- |
| Anthropic | `ClaudeLLMClient`, native SDK | Scripted tests and Shelf. Cost from the catalog; usage-less replies are estimated (`_UsageWatch`, `_EstimatedUsage`) |
| OpenAI | `OpenAIProvider`, Chat Completions | Scripted tests and Shelf |
| Mistral, Nebius | `MistralProvider`, `NebiusProvider` (OpenAI-protocol subclasses) | Scripted tests |
| `free`, `sponsored`, gateways from the catalog (e.g. PIA), local Ollama | `OpenAIProvider` against a configured or catalog base URL | Scripted tests; Ollama needs `BESSER_LLM_ALLOW_CUSTOM_BASE_URL` |
| xAI, Gemini | Only through an OpenAI-compatible gateway | Untested here. Not in `besser/llm/pricing.py` or the default catalog, so priced at the `gpt-4o` fallback rate. Native adapters exist only in BAF |

## Reference implementations

Shallow clones under `harness-baselines/refs/`, read only, nothing executed. Licences checked in each root `LICENSE`. Grok Build's `LICENSE` is the unmodified Apache License 2.0 text (sections 1-9, appendix) preceded by the line "Copyright 2023-2026 SpaceXAI"; the earlier "Apache-2.0" was correct. Its `SOURCE_REV` file names `559751fd…`, an internal revision distinct from the Git commit below.

| Reference and revision | Licence | Read this pass | Decision for BESSER |
| --- | --- | --- | --- |
| [Grok Build](https://github.com/xai-org/grok-build/tree/2bdd1d6a6369de0e8c68132ea4539e9abd9e14a8) | Apache-2.0 | `crates/codegen/xai-grok-sampling-types/src/conversation.rs` (`LengthPolicy::CompleteToolCalls`: run calls only if every argument parses), `xai-grok-sampler/src/retry.rs` (15 retries, 2-30 s, ±20% jitter), `xai-grok-shell/src/session/acp_session_impl/turn.rs` (step-hash no-progress nudge and stop), `session/goal_classifier.rs` (changed vs verified) | Adopted the whole-call rule for unfinished streams (`_streamed_calls_are_whole`). No-progress: a novelty counter rather than step hashes. BESSER's deterministic validation outcome is stronger evidence than a classifier |
| [OpenCode](https://github.com/anomalyco/opencode/tree/6e2ed79282809a266a5e6f2a80a6e1dde243a67c) | MIT | `packages/core/src/tool-output.ts` (2000 lines / 50 KiB, full output saved), `session/runner/step.ts` (cut calls fail explicitly; 3 length stops end the run), `packages/core/src/model-retry.ts`, `session/compaction.ts`, `session/subagent-depth.ts` | Whole-history summary as the last overflow fallback (also Pi). Answer every malformed call with a distinct message |
| [OpenAI Codex](https://github.com/openai/codex/tree/b5f14a17b37bfe554022d900ba130227377fc5f1) | Apache-2.0 | `codex-rs/utils/output-truncation/src/lib.rs` (head+tail, 10,000 bytes), `core/src/responses_retry.rs` (incomplete response terminal), `core/src/tools/parallel.rs`, `core/tests/suite/tool_parallelism.rs` | Call admission at execution, barriers tested for real overlap (earlier pass) |
| [Pi](https://github.com/badlogic/pi-mono/tree/293507f7ebd77e2a522d9bfc47c6586f601f42ec) | MIT | `packages/agent/src/agent-loop.ts` (on a length stop every call fails), `packages/ai/src/utils/retry.ts`, `packages/coding-agent/src/core/tools/truncate.ts` | Keep each skipped result paired; one compaction then an actionable failure |
| [Aider](https://github.com/Aider-AI/aider/tree/5dc9490bb35f9729ef2c95d00a19ccd30c26339c) | Apache-2.0 | `aider/history.py`, `aider/coders/base_coder.py` (`max_reflections`, prefill continue), `aider/repomap.py` | Reuse computed history size; measure retrieval misses before a symbol index |
| [Claude Code docs](https://code.claude.com/docs/en/how-claude-code-works) | Documentation | Loop of gather, act, verify; auto-compaction gives up with an error after a few attempts | Keep model freedom inside deterministic generation and verification |

None of the five handles missing or duplicate tool-call ids, and none dedupes repeated reads; BESSER now does both. Delegation, if ever trialled, must count child work in the parent budget (Grok Build's `acp_session_tests/subagent_usage_fold_tests.rs`) and bound depth (OpenCode's `subagent-depth.ts`).

## Changes, earlier pass (still in place)

* The orchestrator admits the prefix of a batch that fits the remaining customization, repair and run budgets; every other call gets a paired skipped result (`_skipped_tool`). Queued tools check cancellation before their handler. Model dispatch passes the current tool menu, so a generator omitted from it is refused.
* The batch scheduler groups reads with edits of the same normalized path in model order, runs deterministic generators exclusively, and keeps independent file groups parallel.
* Eviction and compaction share one history estimate; work state is built only when a summary is needed and keeps open, blocked, completed and dropped tasks.
* Each started tool has one id shared by its SSE frames and its trace record; the editor updates the matching action, including after SQLite replay.
* The SDK adapters classify a context-window rejection, and the customization loop gets one recovery inference with a shortened history. The earlier record said this recovery also worked in repair. That was false: the repair prompt was the whole first-turn history, so compaction freed nothing. Fixed this pass.

## Changes, this pass

Method: five audits (providers, context, verification and repair, lifecycle and tools, editor) each wrote intentionally failing regressions before any production change; fixes followed. Three independent reviews examined the combined diff, the last one the request guard and the resume reordering; every finding was fixed. The Linux run then found one production race (Lifecycle below). New regression files: `tests/spec_driven_agent/test_harness_{provider,context,verification,tools}.py` (26, 20, 13, 6 tests) and `tests/utilities/web_modeling_editor/backend/spec_driven/test_harness_lifecycle.py` (18). Benchmark tests: `test_benchmark_live.py`, `test_benchmark_tasks.py`.

### Providers (`providers/llm_client.py`, `providers/tool_input.py`, `besser/llm/retry.py`)

| Defect | Change |
| --- | --- |
| Tool arguments decoding to a non-object (list, string) crashed the run | `tool_input_object` turns them into a paired error result |
| Streamed parallel calls merged when a gateway reused an index | A new id arriving with a name opens a new slot |
| A stream ending without `finish_reason` counted as complete | Retried unless every accumulated call is whole (`_streamed_calls_are_whole`, Grok Build's rule); text-only accepted on the last attempt |
| Anthropic replies without usage escaped the cost cap | `_tolerate_missing_usage` / `_UsageWatch` detect it; the call is estimated (`_EstimatedUsage`) and counted as estimated |
| `model_context_window_exceeded` stop reason and the "input length and `max_tokens` exceed context limit" wording were not classified | Both reach the existing overflow recovery (`_CONTEXT_WINDOW_STOP`) |
| A retried stream repeated text in the editor | `_StreamedText` holds back the repeated prefix. If the retry diverges, nothing more is shown for that call (warning logged); the loop still gets the retry's full reply |
| Duplicate or missing call ids broke replay | `_replayable_blocks` assigns fresh ids |
| Mistral `model_length`; empty `choices` from a gateway | `model_length` maps to the `length` stop; empty `choices` retried with the gateway's error text kept |
| `retry-after-ms` and HTTP-date `Retry-After` ignored | Honoured; a past date falls back to backoff |
| Cancel left a stalled stream stuck (`test_run_deadline.py::test_cancel_ends_a_stalled_stream[openai]`, load-dependent) | Root cause: the cancelling thread closed the response and freed the socket descriptor while the reader was about to wait on it. `_StreamGuard.stop` now calls `socket.shutdown(SHUT_RDWR)`; the reading thread closes the response. Stress script, 60 concurrent cancels: stuck in 5 of 6 runs before, 0 of 12 after |
| Cancel and the work-time cap did not reach a call waiting for response headers, nor a non-streaming `chat()` reading its body | `_guarded_request`, next subsection |

### Cancelling a call before or without a stream (`providers/llm_client.py`)

The SDK request runs inside `_guarded_request`, which installs a `_StreamGuard` as the calling thread's guard (`threading.local`). `_guard_requests` wraps each SDK client's connection-pool backend in `_GuardedNetworkBackend`, whose `_GuardedNetworkStream` hands its socket to that guard before each read, write and TLS handshake (`_StreamGuard.attach`). On Stop or deadline the cancelling thread only shuts the socket down; the reading thread gets the error and closes it, and `_StreamGuard.finish` keeps a late stop away from a pooled socket. This covers streaming calls waiting for headers and every non-streaming caller: gap analysis, the requirements judge, Phase 1 generator routing, modify-run model sync, Phase 3 repair, and the non-streaming fallback of Phase 2 and fix turns. Regressions in `test_run_deadline.py`: `test_cancel_ends_a_call_waiting_on_the_server` (both SDKs; `chat_stream` and `chat` stalled on headers, `chat` stalled in the body), `test_the_cap_cuts_a_non_streaming_reply_that_keeps_arriving`, `test_cancel_ends_a_call_over_tls` (passed without a production change).

| Measurement (local servers) | Before | After |
| --- | --- | --- |
| Cancel while waiting for headers | 19.5 s, until the test server gave up (up to the 300 s read timeout in production) | Immediate, `DeadlineReached(cancelled=True)` |
| Deadline while a non-streaming body is still arriving | Full reply returned late | Stops at the deadline |
| Stress, calls left stuck | 60 of 60 per case | 0 in 960 cancels |
| Requests on the wire, with and without the guard | | Byte-identical, 6 of 6 captured |
| File descriptors and threads | | No growth |

The third review confirmed by execution that cancelling one call does not disturb another on a deliberately shared client, and found no poisoned pooled connection and no leak. Costs are under Known limits.

### Context (`agent/compaction.py`, `pipeline/orchestrator.py`, `pipeline/phase3_repair.py`, `agent/tool_executor.py`, `agent/model_inspection.py`)

* One pre-send check for gap analysis, customization and repair: `fit_output_tokens` caps the output reservation to the known served window (never under `MIN_OUTPUT_TOKENS` = 4,096) or raises `ContextBudgetExceeded` (`errors.py`, a `ContextWindowExceeded`) without sending. Its `history_can_help` says whether a shorter history could fit. Customization stops with stop reason `context_window`, which the run record maps to `CONTEXT_WINDOW` and its own stop message.
* Repair overflow recovery: `_reduced_fix_prompt` keeps instructions, every finding, the edit scope and toolchain commands, and turns workspace context and file bodies into references to re-read. `_shrink_fix_history` swaps the opening prompt for that brief, then compacts with `brief=` so the compacted history opens with it. During overflow recovery, when the usual cut cannot shrink the request, `compaction.maybe_compact` summarizes the whole history (as OpenCode and Pi do).
* Tool results are sized to the real remaining window: `LLMOrchestrator._result_share` gives each result in a batch an equal share of the room the last fitted request left (at least `_MIN_RESULT_CHARS` = 4,000), applied by `clip_bulk_body` via `result_chars_cap`. Fixed tool caps remain upper bounds; on an unknown window nothing extra is clipped.
* Duplicate reads already covered by an earlier read's content are stubbed (`ToolExecutor._covering_read`).
* New deterministic tool `read_model` (`agent/model_inspection.py`, requirement `domain`, in `_READONLY_TOOLS`). On a known window where the serialized model exceeds `_REPAIR_MODEL_WINDOW_SHARE` (10%) of it, repair sends a recap (`model_recap`) plus `read_model` instead of the full model.
* Review correction: the first version of the fit double-escaped JSON and over-counted by about 10.7% (100,653 vs 90,919 estimated tokens on 20 real read results); now +0.3%.

| Measurement (scripted, local token estimates) | Value |
| --- | --- |
| 60-class model, customization system prompt | 90,567 chars: model JSON 29,908, endpoint manifest 27,520, inventory 19,546. Tool schemas 11,693 chars |
| Repair prefix on a 60k-token window, 60 classes | 11,091 → 5,328 tokens |
| Same, 120 classes | 18,615 → 6,806 tokens |
| Large and unknown windows | Unchanged except +115 tokens for the `read_model` schema |

### Verification and repair (`pipeline/phase3_repair.py`, `pipeline/constants.py`, `state/agent_trace.py`, `pipeline/orchestrator.py`, `run_report.py`)

* A fix attempt had no no-progress rule and could spend all 40 calls (`_PHASE3_FIX_CALLS`) re-reading one file. A shared novelty counter ends it after `_PHASE3_STAGNANT_CALLS` (= `_PHASE3_FIX_CALLS // 4` = 10) calls with no source change and no new result.
* Attribution above 5,000 lines used head/tail matching: two edits in a 6,000-line file credited 5,986 lines to the AI. Now a patience diff on hashed lines with a linear work budget (`_DIFF_WORK_FACTOR` = 8 × input lines). Adversarial staircase input of 24k lines: 13.0 s → 0.02 s.
* Deterministic harness repairs were credited to the AI. They now run inside `harness_writes` with sources `dependency_pin`, `dockerfile_repair`, `frontend_scaffold_repair` and `scaffold_requirements_restore`.
* The run report gained an Outcome section (`run_report.py`).
* Not changed: an audit proposed reporting runs with unconfirmed findings or an unstartable runtime as `completed_unverified`. That outcome already exists in `run_record.py` for gaps in the run's own checks and for handed-off work. Upstream tests (`tests/spec_driven_agent/test_runtime_not_checkable.py`, `tests/utilities/web_modeling_editor/backend/spec_driven/test_done_verdict.py`) assert plain `completed` plus `notConfirmedCount`, `checksOff` and the stop message for these two cases, which reads as deliberate maintainer policy. Listed under decisions.

### Lifecycle and tools (`routers/spec_driven_router.py`, `services/spec_driven/{runner,runtime,sse_events,run_record}.py`, `agent/tool_executor.py`, `besser/utilities/subprocess_env.py`)

* A refused resume wiped the stored run. The runner now validates first (`LLMOrchestrator.check_resumable`) and holds frames until `resume_accepted`; after a refusal the workspace and checkpoint are byte-identical and the message names no server path.
* Resume raced the previous attempt's clean-up (found by the Linux run). `_stream_with_slot_release` freed the run id before `runner.release_disk` finished, and that clean-up rewrites the checkpoint (`mark_dependencies_removed`), so a resume arriving in the window ran while the old clean-up was still deleting dependencies and rewriting the checkpoint in the same workspace (the lifecycle test failed in 25-29 of 100 runs on Linux, 100 of 100 with the ordering forced). Now the capacity slot is freed first and the run id only after clean-up (`_release_run_after_cleanup`, which logs a clean-up error with the run id). `resume_smart_gen` reserves the id before looking for the checkpoint and answers 409 with a clean-up-specific detail and `Retry-After` (`_CLEAN_UP_RETRY_AFTER_SECONDS` = 5) during clean-up. `ActiveRuns.mark_cleaning_up` makes a cancel during clean-up answer `not_found` as before; otherwise the editor would label a finished run as user-cancelled. Proof on Linux: 200 of 200 runs of the test and 20 of 20 whole-file runs. Regressions: `test_harness_lifecycle.py::test_a_resume_waits_for_the_previous_attempts_cleanup`, `test_concurrency_and_config.py::test_resume_during_the_clean_up_answers_409_with_a_retry_hint`, `test_a_failing_clean_up_is_logged_and_still_frees_the_run_id`. Checkpoint writes were already atomic.
* The worker-to-SSE queue silently evicted events (5,000 calls delivered 1,186 starts and 2,792 finishes). Now `_EVENT_QUEUE_MAXSIZE` = 2,048 with bounded backpressure for must-deliver events (wait up to `_EVENT_PUT_TIMEOUT_SECONDS` = 30, then lost, logged at error and counted in `CostEvent.lostEvents`). Only `TextDeltaEvent` and `CostEvent` (`_COALESCIBLE_EVENTS`) may be dropped, counted in `droppedEvents`.
* An `Idempotency-Key` handed any caller the run it mapped to. The key is now bound to `_request_fingerprint`, an HMAC (per-process `idempotency_secret`) of the canonical request plus SHA-256 digests of the API key and demo token; a mismatch is 422 without naming the run. Keys live 900 s; at `_IDEMPOTENCY_MAX_KEYS` = 10,000 live keys a new start runs unrecorded rather than evicting one.
* Workspace-wide search and listing raced edits in the same batch; they are now barriers in the scheduler.
* The run-record guard (`_is_run_record`) compares case-insensitively.
* A host `JAVA_TOOL_OPTIONS` no longer reaches subprocesses: when it is set, children get exactly `JVM_MITIGATION_TOOL_OPTIONS` (the Dockerfile's CVE mitigation flags). The Dockerfile comment was updated to match.
* An upstream test, `test_run_record.py::test_a_modify_run_that_fails_records_its_own_facts_and_no_error_text`, was flaky by construction: it asserted "404" absent from text holding a random uuid hex. It now ignores 404 inside hex ids and numbers and still catches a leaked "Error code: 404".

### Editor (pinned submodule, committed locally as `b4107fdb`: 14 modified files, 1 new)

`droppedEvents` / `lostEvents` notes in the run view (`specDrivenSlice.ts`, `types.ts`, six locales), the backend's error detail shown on run-start HTTP errors (`useSpecDrivenTrigger.ts`, new `useSpecDrivenTrigger.contract.test.tsx`), and regenerated OpenAPI types (`openapi/besser-openapi.json`, `shared/api/generated/besser-openapi.d.ts`). Core's `docs/source/spec_driven_agent/{api,how_it_works,runs,tools}.rst` and `web_editor_backend.rst` were updated alongside, including the 409 with `Retry-After` during clean-up.

### Step-up plan tickets (4 December 2026, uncommitted)

Tickets of `harness-out/STEP-UP-PLAN.md` section 6, executed on top of `271e7e66e`. Each one has a regression that failed on the tree before it; each was reviewed adversarially and verified independently, and review findings were fixed. Nothing was reverted. Ticket ids are the plan's.

| Ticket | Before | Change | Proof |
| --- | --- | --- | --- |
| S13 RunOutcome | The runner and the Shelf benchmark read the run's end from the orchestrator's private state; a renamed attribute read as `completed`. A resumed run's `run_end` trace had no cost or blocker count | New `outcome.py`: `StopReason` (`StrEnum`, 11 values with S27) and frozen `RunOutcome`. `LLMOrchestrator.run_outcome` reads state directly (a rename raises `AttributeError`, an unknown stop `ValueError`); `settle_open_setup`; `_trace_phase3_exit` / `_trace_run_end` shared by run and resume (`turns`, cost, findings, `unresolved_blockers`). `runner.py` and `benchmark_shelf.py` read only the outcome; the runner's `_verification_gaps` is gone | `test_run_outcome_contract.py` (AST scan of both readers, rename and unknown-stop cases, resume `run_end`); fake helper `.../spec_driven/_fake_outcome.py` |
| S49 Repair progress | Turns 2 and 3 of a fix attempt were sent (non-streaming, up to the 300 s read timeout) with a tool's "executing" as the card's last frame | `phase3_repair._phase3_fix_turns`: before each later turn's `_infer_with_recovery`, `_report_round_step("waiting for the model's repair reply (fix turn N)")`; turn 1 keeps the attempt's "fixing N blockers" step. Existing `StepEvent` path, no new event | `test_repair_progress_step.py` |
| S27 Harness-cause refusals | With no sandbox, a scripted run's `run_command` was refused 8 times in a row and the run never stopped | `tool_executor.HARNESS_CAUSE` (`cause: "harness"`) on the sandbox refusal and the missing PyTorch / TensorFlow errors. `_execute_single_tool` keeps them out of `_is_stuck` and the per-file streak and counts `_harness_refusals_in_a_row` (a read neither counts nor resets; any other call resets). `edit_loop_guards._stop_phase2_if_harness_unavailable` stops at `_HARNESS_REFUSAL_STOP_AT` = 3 with `StopReason.HARNESS_UNAVAILABLE`; `run_record._STOP_REASONS` entry, a path-free stop message, outcome `failed` | `test_harness_cause_refusals.py` (incl. reads alternating with refusals) |
| S09 Route-kind pricing, jitter | An unpriced id on a server-paid route (sponsored, free-tier cloud, catalog gateway) could price at $0 through the local-model name rule. Backoff had no jitter | `besser/llm/pricing.py`: `ROUTE_KINDS`, `resolve_route_kind`, `has_free_marker`, `_is_free_on`; `price_basis` / `get_pricing` take `route_kind`; on `server_paid_gateway` only a `:free` / `-free` id is $0. `retry.backoff_seconds` jitters by `BACKOFF_JITTER` (±20%, seam `_uniform`), never above the cap; `Retry-After` unjittered. `llm_client`: `UsageTracker` and the price record carry `route_kind`; `OpenAIProvider(server_paid_routes=)` and `_route_kind` replace `_is_billed_route`; the free tier's self-hosted fallback stays `self_hosted` | `test_paid_model_is_not_free.py`, `tests/llm/test_backoff_jitter.py` |
| S25 Pre-call cost fit | Spend was checked only between calls, so one request's output reservation could overshoot the cap | `deadline.fit_max_tokens`, `CostCapReached(DeadlineReached)` with `cap_spent`. `LLMOrchestrator._send_fitted(cost_limit=)` → `_cost_fitted_max_tokens`: `max_tokens` capped to what the dollars left buy after the input (priced at max(input, cache_write) plus the fit margin); below min(`MIN_OUTPUT_TOKENS`, requested) nothing is sent. Phase 2 passes its share; `_stop_phase2_on_spend(cap_spent=)` gives `cost_cap` only when the whole cap is short. Review fix in `runner.py`: a `cost_cap` stop under the cap now sends the `COST_CAP` frame ("the next step would pass $cap"); the free tier keeps its no-dollar wording | `test_pre_call_cost_fit.py`, `.../spec_driven/test_cost_cap_stop_under_cap.py`. Shelf request chars identical with and without the fit |
| S48 Per-tier kill switch | No way to stop a keyless tier or the shell without a redeploy | `BackendSettings.llm_tier_switch_file` (`BESSER_LLM_TIER_SWITCH_FILE`, default `besser_tiers_off` beside the run store). `runtime.switched_off_tiers` reads it on every call: missing = nothing off; unreadable, over 4 KB, not UTF-8 or an unknown word = `free`, `sponsored` and `shell` off (content never logged). `spec_driven_router._refuse_switched_off_tier` on `/generate` and `/resume`: 503 `{"code": "tier_disabled", "tier": ...}`, `Retry-After` 600. `SmartGenerationRunner(shell_switched_off=)` runs without shell tools and records `SHELL_SWITCHED_OFF_WARNING`; the switch never turns the shell on. Runbook in `production_deployment.rst` | `.../spec_driven/test_tier_kill_switch.py` |
| S05 Container limits, OOM priority, store volume | Linux children had `oom_score_adj` 0; the smartgen container had no memory, pid or CPU limit; the run store sat in `/workspace/runs` beside the run workspaces | `docker-compose.prod.yml`: `mem_limit`, `pids_limit`, `cpus` on `besser-wme-smartgen` (env-overridable), store on volume `smartgen_run_store`. `process.apply_child_limits` (preexec) writes 1000 to `/proc/self/oom_score_adj` on Linux, failing the spawn if it cannot; used by `run_bounded`, the network selftest and the shell session's bwrap launch. `sandbox._mount_args` hides the run store's directory with a tmpfs, which a store under `/var` would otherwise expose to every sandbox | `test_sandbox_oom_priority.py`, `backend/test_prod_compose_limits.py`; Linux image 0 → 1000. Non-privileged proof remains (S51) |
| S19 Per-process limits | Agent children ran with the worker's own file-size, open-file and CPU limits | `apply_child_limits` also sets `CHILD_MAX_FILE_BYTES` 1 GiB, `CHILD_MAX_OPEN_FILES` 8192, `CHILD_MAX_CPU_SECONDS` 7200 (`_limit_resources`; soft = hard, clamped to the worker's hard limit). Added at `start_pasta` and ruff (`toolchain._collect_ruff_issues`), which now also treat `SubprocessError` as a failed start. The spawn sites inside `runbook._PROBE_TEMPLATE` (a probe script run inside already limited commands) are allowlisted | `test_spawn_limits.py` (AST scan of every spawn site with its allowlist; on Linux a 3 GB `dd` stops at 1 GiB). Non-privileged proof remains (S51) |
| S07 Django child env (half) | `startproject` / `startapp` children got `os.environ`, API keys included | `DjangoGenerator.generate` uses `besser.utilities.subprocess_env.safe_subprocess_env()` (allowlist, secret-looking names removed, `PATH` / `PYTHONPATH` kept) | `tests/generators/django/test_django_child_env.py`. Deferred: the "backend never falls back to the env key" half (`runner.py`, `llm_client.py`) |
| S08a Production CORS | With `CORS_ORIGINS` unset, production granted CORS to `http://localhost:5173` | `docker-compose.prod.yml`: both backend services set `CORS_ORIGINS=${CORS_ORIGINS:-https://editor.besser-pearl.org}`. Code default and local compose unchanged | `backend/test_prod_cors.py` (preflight through the real app in a fresh interpreter) |
| S08b `session_id` query | The GitHub session id was accepted in the URL (deprecated query parameter), where it reaches access logs | `github_oauth.github_session_id` reads only `X-GitHub-Session`; `github_logout` requires the `LogoutRequest` body; the query fallback of both is removed. Editor OpenAPI artifacts regenerated | `backend/test_github_oauth.py`; `check_openapi.py` green |
| S14 Validator calibration v1 | Untouched generator output had never been swept for false positives; one existed: an instance method running its body through `await wrapper(...)` was a fake-success blocker | `contract_checks._lint_python` accepts `await wrapper(` as execution machinery. Corpus: `_verify_workspace` (sweep on and off) over untouched FastAPI output of 7 models, 4 recorded `web_app` trees, 13 seeded mutations; `fixtures/calibration/finding_prefixes.json` lists every scanned literal with its severity or a reason | `test_validator_calibration.py` (fails when a prefix is added or removed) |
| S21 Fail-closed finding default | An unknown finding prefix fell to a silent default | `validation/issues.py`: `KNOWN_FINDING_PREFIXES`, explicit `_WARNING_PREFIXES` rows; an unknown message goes to `_unclassified_finding`, which raises `UnclassifiedFinding` under pytest and otherwise returns a logged warning; `is_not_confirmed` counts it unless stored as a blocker. Replaying the kept live runs changed no run's counts | `test_finding_default.py` |
| S28 Tool classification | Write tools were listed by hand in four sets with nothing checking they agree | Test only; `pipeline/constants.py` comment says `_READONLY_TOOLS` means "not loop-counted" (set unchanged). A dummy path-writing tool added to one set fails the audit (serial key, write sets, run-record guard) | `test_tool_classification.py` |
| S03 Shelf scorer calibration | The Shelf scorer had no reference solution and no wrong one | `shelf_app.apply_reference`, `apply_omitting_empty_libraries` via `_add_stats_routes` (routes placed before the generated routers; fails loudly if the scaffold anchor changes) | `test_benchmark_tasks.py::test_shelf_reference_passes`, `::test_shelf_scorer_catches_omitted_empty_library` |
| S04 Adjudicate kept blockers (kept workspaces) | See 'Judge precision, measured live' | `benchmark_clinic.requirement_checks`, `adjudication_check`, `adjudicate` | 0 of 4 partials right; the 6 E0 workspaces wait for S12 |
| S02b Network guard (partial) | A test in `tests/spec_driven_agent` could open a public socket unnoticed | `tests/spec_driven_agent/conftest.py::_network_guard` (autouse) patches `socket.socket.connect` / `connect_ex` and `socket.create_connection`; non-loopback attempts raise and fail the test at teardown even if swallowed; `@pytest.mark.live_network` opts out (registered in `pyproject.toml`) | `test_network_guard.py`. Partial: the stamp columns of S02 are deferred (they read `RunOutcome`, lane full). The 4 `test_benchmark_live.py` failures seen in the ticket's acceptance run did not recur (integration run 3; a rerun of that file with the guard tests: 23 passed, 2 skipped) |
| S17 Store lock, honest health | Two processes could open one run store and the second would mark the first's live runs interrupted. `/health` always answered `{"status": "ok"}` | `run_manager._lock_store`: non-blocking `fcntl.flock` on `<store>.lock` before connecting and before interrupted-marking (`RunStoreLocked`; skipped for `:memory:`, warning without `fcntl`); `close` releases; `writable` runs `BEGIN IMMEDIATE`. `backend._unavailable_reason`: 503 `{"status": "unavailable"}` when the store is missing or unwritable, or the sandbox selftest fails while `_sandbox_is_mandatory`; the reason goes to the log only | `.../spec_driven/test_store_lock_and_health.py`. No internal listener for the detail (plan asked for one) |
| S52 Sweeps off the event loop | The three retention sweeps ran on the event loop (a 1.5 s sweep stalled a 10 ms heartbeat 1.5 s) | `asyncio.to_thread` in `cleanup._periodic_cleanup`, the `backend.lifespan` startup cleanup and `DurableRunManager.periodic_sweep` (`sweep_expired`; the connection is `check_same_thread=False` under an `RLock`) | `backend/test_sweeps_off_loop.py` |
| S53 Bounded import reading | After the import timeout, the AI reading thread stayed blocked in its model call | `github_sync._AIReading`: a `Deadline(lambda: None)` and an `@under_deadline` `propose`, run through `asyncio.to_thread`; `_read_repo_with_ai` cancels the deadline in `finally` (timeout, `CancelledError`, any exit), so the provider guard shuts the socket | `.../spec_driven/test_import_ai_read_bounded.py` (timing-sensitive under heavy parallel load) |
| S11 Validation failure is not a defect (editor) | A timed-out or failed validation request sent a paid `[auto-fix]` repair for a defect that did not exist | `useAssistantLogic.ts::handleModelApplied` returns on `result.failure` with a warning; an in-flight repair is settled with `autoFixInterruptedMessage` | `useAssistantLogic.validationFailure.test.tsx` (4 cases) |

Not done, and why. Live spend or provider keys (D3): S12 (E0 baseline), S46, S34, S41, S45, S55. Waiting on the E0 baseline: S15, S16, S22 (also D2), S24, S26, S30, S31, S35 and through it S38-S40, S42, S50, and the E0 half of S04. Needs a non-privileged verify image with `passt` (S51, which needs package downloads outside the repository): S06, S20, the non-privileged proofs of S05 and S19, then S43, S44. Maintainer decisions or production access: S18 (D9, trusted proxy; without it every client behind the host proxy shares one IP), S36 (D10), S37 (D1, D10). Modeling-agent repository, not touched in this run: S33, S54. Next batch for file and lane capacity: S10, S23, S32, the S02 stamp columns, the S07 key-fallback half. S47 needed no change: every `PLANNING_MODEL` and catalog id already has a non-default price; gateway-only xAI / Gemini ids fall to the `gpt-4o` rate and `pricing._warn_unpriced` already warns.

## Measured results

All results below are scripted or offline. Commands run from the core worktree root after `. venv/bin/activate`.

| Suite (macOS) | Before this pass (`89363f9c` + earlier patch) | Final state |
| --- | --- | --- |
| Core agent + worker + web generator | 7,945 passed, 54 skipped, 1 xfailed, 1 failed (`test_cancel_ends_a_stalled_stream[openai]`, the cancel bug above) | Covered by the full tree |
| Entire `tests/` tree (`python -m pytest tests/ -n auto -q`) | Not run | 16,898 passed, 179 skipped, 4 xfailed, 2 failed: the two Java compile tests (`test_java_generator.py::test_generated_java_compiles`, `test_java_shared_type_collections.py::test_role_based_helpers_compile`). `/usr/bin/javac` on this Mac is the system stub ("Unable to locate a Java Runtime"); both pass on Linux |
| Modeling Agent | 5,363 passed, 37 skipped; routing oracle 939/939 | Unchanged repository |
| BAF (examples dir excluded, CPU torch) | 172 passed, 7 skipped | Unchanged repository |
| Editor, spec-driven Vitest | 459 tests / 31 files | 470 tests / 32 files passed |
| Editor, whole webapp | 3,928 passed, 7 skipped | 3,939 passed, 7 skipped. One intermittent unhandled teardown error from the untouched `ModelHistoryDialog.test.tsx` appeared once in a full run and does not reproduce in isolation on either tree |
| Editor typecheck | 77 errors, identical with and without the patch | 77 errors |

Final macOS gates: ruff "All checks passed!", `lint-imports` "Contracts: 4 kept, 0 broken.", docs gate exit 0. An earlier full-tree run also failed `tests/generators/test_generator_registry.py::test_agent_tool_schemas_match_the_snapshot`: `read_model` had been added without updating `tests/generators/snapshots/agent_generator_tools.json`, and the scoped runs did not include `tests/generators`. The snapshot is updated.

`npm ci` fails at the editor pin (lockfile out of sync for postcss and source-map-js), unrelated to these patches. `i18n:validate` fails on about 155 keys per locale that were already missing.

**Linux verification.** Local Docker image `besser-harness-verify:latest`: `python:3.12-bookworm`, bubblewrap 0.8.0, OpenJDK 17, Node 22, Debian `chromium`, unprivileged user `tester`, container run with `--privileged`. Dockerfile and `run.sh` are under `BESSER-Experimental/harness-baselines/linux-verify/`, outside the repository; `run.sh` copies a read-only snapshot of the tree, installs it editable and runs each step; logs of the final state are in `logs-final2/`. Proof of a working sandbox (`proof.log`): `bwrap --ro-bind / / true` succeeded as `tester` and `besser.spec_driven_agent.execution.sandbox.sandbox_selftest_error()` returned no error.

| Linux step, final state | Result |
| --- | --- |
| Entire `tests/` tree | 16,953 passed, 124 skipped, 4 xfailed, 0 failed |
| Sandbox-related files (every test file naming bwrap, bubblewrap, the shell sandbox or symlink escape) | 363 passed, 10 skipped: 6 need `pasta` (passt) for a private network, 2 run only in the simulator image, 1 platform fallback, 1 the opt-in web app (run separately) |
| Opt-in generated web app (`BESSER_TEST_BUILT_WEB_APP=1 ... test_regenerate_web_app.py -k builds_renders`) | Passed: npm build, backend, Chromium render under bubblewrap |
| Shelf default, `--context`, `--reject-context` | Exit 0, acceptance passed on both adapters |
| Shelf `--prepare` then `--score` on the untouched starter | Fails for the right reasons under the real sandbox: boot ok, assertion failures |
| `test_benchmark_tasks.py`, `test_benchmark_live.py` | 13 passed |

The 124 Linux skips, from the run's skip summary: 48 BAF (`baf`) not installed, 29 Alloy (`JAVA_HOME` / `BESSER_ALLOY_JAR` unset), 24 PyTorch, 1 needing both BAF and PyTorch, 8 live-backend or live free-tier tests without their environment variables, 6 `pasta`, 2 NTFS-only, 2 simulator image only, 1 recorded-traces folder (`BESSER_REPLAY_TRACES`), 1 sandbox platform fallback, 1 Sphinx, 1 opt-in web app.

| Shelf offline benchmark (macOS) | Before | After |
| --- | --- | --- |
| Default, both adapters | 7 requests, 16 tool calls, acceptance passed | 7 requests, 16 tool calls, 0 compactions, passed. Request chars 282,200 Anthropic / 284,611 OpenAI |
| `--context` (31 checks of stable history) | 0 work-state builds | 0 builds |
| `--reject-context` | 8 requests, 1 compaction, passed | 8 requests, 1 rejection, 1 compaction, passed (269,103 / 271,836 chars) |

**After the step-up tickets (integration run 3, 4 December 2026).** Logs: `harness-baselines/exec/integration-3/logs/` (Linux) and `exec/integration-3/macos_full.log`. The Linux image is the one above, run on a snapshot of the working tree.

| Gate | Result |
| --- | --- |
| Entire `tests/` tree, macOS | 17,165 passed, 187 skipped, 4 xfailed, 2 failed: the same two Java compile tests (system `javac` stub) |
| Entire `tests/` tree, Linux | 17,226 passed, 126 skipped, 4 xfailed, 0 failed; sandbox selftest OK (bubblewrap 0.8.0) |
| Linux sandbox-related files / opt-in web app (npm build, Chromium) | 387 passed, 10 skipped / 1 passed |
| Shelf offline, macOS and Linux | Default 7 requests, 16 tool calls per adapter; `--reject-context` 8 requests, 16 tool calls; `--context` 31 checks, 0 work-state builds (estimated 18,400 tokens); acceptance passed on both adapters. Linux: starter `--score` fails as expected, benchmark tests 35 passed |
| `ruff check besser/`, `lint-imports`, `docs/check_docs.py --offline` | Exit 0; 4 contracts kept, 0 broken. `check_openapi.py` green in the S08b, S17 and S48 proofs |
| Editor webapp Vitest / typecheck | 3,943 passed, 7 skipped (402 files; +4 from S11) / 77 errors, unchanged |

Earlier-pass evidence, kept because nothing since contradicts it: on `831853dd` the budget admission, cancel-between-edits, read-between-edits, omitted-generator and work-state checks each changed from the failing to the passing behavior in dedicated regressions. The scripted context rejection recovered both adapters from a failed to a passing acceptance (rejected requests 56,927 / 57,364 chars, recovery requests 33,517 / 33,905). Single-observation Shelf wall times varied in direction between repetitions and are not evidence of a speed difference.

## Evaluation tooling

| Tool | What it does |
| --- | --- |
| `tests/spec_driven_agent/scripts/benchmark_shelf.py` | Offline Shelf run; `--context`, `--reject-context`; `--prepare DIR` / `--score DIR` for an equal-budget comparison against another harness (`--unsandboxed` scores Shelf without the Linux sandbox; without it `--score` refuses when `sandbox_selftest_error()` reports one); `--task shelf` or `--task clinic`; `--live` |
| `--live` | Real orchestrator against a real provider. Key from the environment only (`KEY_ENV` per provider), `--max-usd-per-run`, `--max-usd-total`, `--repeat`, repeatable `--model` and `--task`, optional `--max-turns` / `--timeout-seconds`, one JSON line per run with `--out` |
| `tests/spec_driven_agent/scripts/benchmark_clinic.py` | Clinic task with a calibrated scorer (`score_clinic`): the untouched starter fails with 9 diagnostics, the reference solution (`apply_reference`) passes, a deliberately wrong overlap rule fails |

Outstanding comparison, not run (no API key was available to the session in this pass):

```sh
ANTHROPIC_API_KEY=… python -m tests.spec_driven_agent.scripts.benchmark_shelf --live --provider anthropic \
  --model claude-sonnet-5-5 --model claude-opus-5-5 --task shelf --task clinic --repeat 3 \
  --max-usd-per-run 1.25 --max-usd-total 15 --out live.jsonl
```

Both model ids are in `besser/llm/data/model_catalog.json`. Anthropic cost in the JSONL is a catalog estimate, not a billed amount.

Other reproducible coverage: Modeling Agent `tests/test_diagram_handlers.py`, `tests/test_class_diagram_fidelity_rules.py`, `tests/routing_eval/run.py --oracle`; core `test_regenerate_web_app.py`, `test_stack_follows_routing.py`, `test_non_web_target_quality.py`, `test_resume_modify.py`, `test_ui_screen_check.py`, `test_scripted_loop_structure.py`, `test_phase3_stall_guards.py`, `test_api_probe.py`, `test_known_incompatible_dependency_pins.py`, `test_malformed_tool_arguments.py`, `test_provider_error_classification.py`, `test_adaptive_context_window.py`, `test_run_requests.py`, `test_run_deadline.py`, `test_tool_block_serialization.py`, `test_resume.py`, `test_workspace_symlink_escape.py`, `test_shell_sandbox.py`; backend `test_durable_runs.py`, `test_run_evidence.py`, `test_concurrency_and_config.py`; opt-in live `tests/live/test_spec_driven_free_e2e.py`.

### Live runs of BESSER (4 December 2026, Anthropic API, macOS, no sandbox)

First live evidence for this harness. `--live`, three repetitions per cell, $1.25 per-run cap. All 12 runs plus one smoke run cost $4.19 (catalog estimate; Anthropic reports no cost). Raw records: `BESSER-Experimental/harness-out/live/live.jsonl`.

| Task | Model | Accepted by scorer | Wall clock median (range) | Mean cost | Requests | Tool calls | Repair attempts |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| Shelf | claude-sonnet-5-5 | 3/3 | 51 s (47-64) | $0.11 | 12-14 | 13-18 | 0 |
| Shelf | claude-opus-5-5 | 3/3 | 66 s (63-71) | $0.26 | 14-15 | 14-17 | 0 |
| Clinic | claude-sonnet-5-5 | 3/3 | 111 s (107-115) | $0.29 | 19-25 | 28-32 | 1 each |
| Clinic | claude-opus-5-5 | 3/3 | 168 s (130-189) | $0.69 | 18-31 | 21-38 | 1-2 |

First worker progress callback 1.2-1.8 s in every run. No compaction and no context-window recovery occurred: these tasks are too small to exercise either. Cache reads were 111k-605k tokens per run against 35k-94k uncached input.

What the runs showed beyond acceptance:

* **Judge blockers the scorer did not corroborate.** Three of six Clinic runs ended with one or two `requirement partial` blockers from the requirements ledger (for example status stored as the enum name, a bulk-create path, "existing CRUD must keep working" judged partial because the specified overlap check changes create). The scorer accepted all three applications. The repair attempt reverted or made no edit. Adjudicated since: false alarms (see 'Judge precision, measured live').
* **Every Shelf run carried one `requirement unverified` warning** for the task's "verify by exercising the API" sentence, which the ledger treats as a requirement on the application.
* **Tool defect found and fixed:** the `outcome` column of the live record was the Phase 2 stop reason, so runs with unresolved blockers read `completed`. It now comes from the product's own `RunFacts.stop`; the tool also gained `--keep-workspaces`, `--variant` and a `clean` column.

These are 12 runs on two small backend tasks with one provider. They show the live path works and give a cost and latency baseline. They do not establish parity with another harness.

**Counterexample-backed partials (4 December 2026, after the kept-workspace runs).** Across 15 live Clinic runs the scorer accepted 15, yet 6 ended `completed_with_blockers` on `requirement partial` verdicts that the judge's own notes did not back ("leaning implemented", "no concrete regression is proven", "marked partial only because a file was omitted"); showing the omitted `bal_stdlib.py` to the focused re-judge left the rate unchanged (3 of 5 clean after, 6 of 10 before). No repair could retire them: nothing named a case to make pass, and an attempt without an edit is never judged again. The judge's verdict schema (first judgment and focused round) now has a `counterexample`, and its prompt says a partial needs one. Checked in code: a partial with one is a `requirement partial:` blocker carrying it into the finding and the fix prompt; without one it is not confirmed (never a blocker, never repaired). Merged with origin/development (December 2026), which had built the same rule independently: its shape (`operation`, `outcome`) and its check (`requirements_ledger._shows_gap`: the route is declared or a page calls it, or the file exists; otherwise `unverified` with `gap_not_shown`) replaced this branch's four-part shape (`input`, `expected`, `actual`, `location`); the hedge-word check moved onto `outcome`. `missing` is unchanged. The extraction also gets a kind `instruction` for sentences telling the builder how to work or verify (the Shelf R8 "verified by exercising the API" of 9 of 9 Shelf runs): recorded, not judged, no finding. Regressions replay the kept runs' recorded verdicts (`tests/spec_driven_agent/test_requirement_partial_counterexample.py`). Live effect: measured, see 'Judge precision, measured live'; the extractor-side `instruction` kind did not fire live and the classification moved to the judge.

### Judge precision, measured live (4 December 2026)

The uncorroborated blockers were adjudicated on a kept workspace (`harness-out/live/kept/clinic-claude-sonnet-5-5-3`): the app was started and exercised, and every blocker examined was a false alarm (the judge's own notes read "leaning implemented" and "no concrete regression is proven"). Three changes followed, each measured on Clinic and Shelf with claude-sonnet-5-5:

| State of the tree | Clinic accepted | Clinic clean (no blocker) | Repair attempts per Clinic run | Clinic median wall clock | Clinic mean cost | Shelf runs carrying the process-sentence warning |
| --- | --- | --- | --- | --- | ---: | --- |
| Before (`live.jsonl`, `clinic-kept.jsonl`) | 7/7 Sonnet (15/15 with Opus and post-fix runs) | 5/7 Sonnet (9/15 overall) | 1 on most | 104-111 s | $0.25-0.29 | 3/3 |
| Omitted-library re-judge only (`clinic-after.jsonl`) | 5/5 | 3/5 | 0-2 | 139 s | $0.33 | not run |
| Plus counterexample rule (`after-cx.jsonl`) | 5/5 | 5/5 | 0 | 89 s | $0.22 | 4/5 |
| Plus judge-side instruction verdict (`after-instr.jsonl`) | 2/2 | 2/2 | 0 | 86 s | $0.21 | 0/2 |

* **Omitted-library re-judge** (`requirements_ledger.build_app_digest_details`, `named_digest_gaps`): a partial that rests on the never-shown `bal_stdlib.py` is judged once more with it shown. Correct, but it did not change the rate: the judge still answered partial.
* **Counterexample rule** (`requirements_ledger._shows_gap`, called by `verify_evidence`): a `partial` verdict blocks only when the judge supplies a counterexample checked in code (it names a declared or called route, or a file the app has, and its outcome has no hedge words). With one it blocks and the text reaches the fix prompt; without one it is a `requirement unverified` finding in the not-confirmed class and triggers no repair. `missing` verdicts block as before. This follows the policy already pinned by `test_runtime_not_checkable.py` and `test_done_verdict.py`. Ten existing tests that built a partial with no counterexample were given one and keep their assertions; each has a mirror case.
* **Instruction verdict** (`requirements_ledger.instruction_refused`, `_instruction_verdict`): the extractor never labels process sentences (kind empty on 60 of 60 items), but the judge recognises them, so the judge may classify an item as an instruction to the builder. Code refuses that classification for anything with a behaviour kind, a model-element name, a route, method or status code. Such items are recorded, counted (`counts.instructions`) and produce no finding.

Sample sizes are small (2 to 7 runs per cell) and one provider, one model. The direction is consistent on every measure. Total live spend for all series: $9.07 (catalog estimate). Counterexamples are not executed yet; running them through the existing API probe is the natural next step. Maintainer decision still open: whether `kind` should become required at extraction.

**Recall check of the counterexample rule on the kept workspaces (S04, 4 December 2026).** The rule turned these blockers into `unverified`; were any of them real defects? Each adjudicable `requirement partial` blocker was set against a black-box check fixed before the verdicts were read (scoring rules in the docstring of `tests/spec_driven_agent/scripts/benchmark_clinic.py`; checks `requirement_checks`, clause found from the requirement text by `adjudication_check`, never from the R-id). Calibration (`tests/spec_driven_agent/test_benchmark_tasks.py`): the reference passes all eight checks; the untouched starter passes `starter_crud` and fails exactly `overlap_refused`, `concurrent_create`, `schedule_by_date`, `cancel_frees_slot`; the `<=` overlap solution fails exactly `same_end_start_allowed`. Run in `besser-harness-verify:latest` (privileged; the Clinic scorer runs generated code unconfined, the container is the isolation) on copies of the workspaces from `harness-out/live` mounted read-only; log `harness-baselines/exec/s04b/logs/s04-adjudication.log` (checker sha256 `5bd88853…`; calibration 18 passed, `s04b/logs/s04-calibration.log`). All eight checks passed on all three apps. That log replaces the first run's (`exec/s04/`, checker `d86d93e1…`, same verdicts): review found that the first `concurrent_create` passed when a parallel request got no answer or a created record did not read back, so it could not tell "no overlap" from "no answer". It now fails such a round as `incomplete:` and `adjudicate` reports that blocker `not adjudicated` (rule 4, added after the first verdicts; it can only withdraw a verdict).

| Workspace | Blocker (requirement text) | Rule | Check | Result | Verdict |
| --- | --- | --- | --- | --- | --- |
| `kept/clinic-claude-sonnet-5-5-3` | R12 status is one of scheduled, cancelled or completed | 3 | `status_values` | passed | false alarm |
| `kept/clinic-claude-sonnet-5-5-3` | R15 existing CRUD API and model keep working | 2 | `starter_crud` | passed | false alarm |
| `kept-after/clinic-claude-sonnet-5-5-1` | R14 existing CRUD API and model keep working | 2 | `starter_crud` | passed | false alarm |
| `kept-after/clinic-claude-sonnet-5-5-2` | R1 overlap refused (note: race window, no DB-level guard) | 1 | `concurrent_create` (5 parallel pairs) | passed: all 10 requests answered, every created record read back, no overlap stored | false alarm |

Partials right in 0 of 4 adjudicated cases, below the plan's §10 revert threshold (>50%): the counterexample rule stays. Limits: four blockers, one model. The concurrent check runs the app as the scorer does (one uvicorn process, SQLite); the delivered `create_appointment` is `async def` with no `await` between the overlap query and the commit, so under that server the window cannot open. Under several worker processes it could, which no task clause or scorer asks for. Remains: the 6 E0 Clinic workspaces (S12, needs spend). The new `other_doctor_and_cancelled_never_block` check also found that the reference solution refused a new cancelled appointment on an occupied slot (it compared the request's enum with the ORM's enum, two different classes); the reference now compares the value. `score_clinic` never exercised that sub-rule and is unchanged.

### Reference side of the comparison (one attempt each, 4 December 2026)

The two tasks were given to Claude Code subagents as a reference harness. Each got a fresh `--prepare` starter and its `TASK.md`, was confined to that directory, and was scored afterwards with `--score` (Shelf with `--unsandboxed` on macOS).

| Task | Model | Scorer | Tool calls | Wall clock |
| --- | --- | --- | ---: | ---: |
| Shelf | Sonnet | passed | 4 | 24 s |
| Shelf | Opus | passed | 17 | 166 s |
| Clinic | Sonnet | passed | 7 | 40 s |
| Clinic | Opus | passed | 13 | 182 s |

This shows both tasks are solvable as written and that the scorers accept independent solutions with different route names. It is not the head-to-head: one attempt per cell, no spend or token caps, a subagent inside a larger session and not a standalone harness run, and no BESSER live run to set beside it. BESSER's only figure for Shelf is the scripted one (7 requests, 16 tool calls, accepted). The equal-budget comparison still needs the `--live` runs.

## Resume here

The worktree is `BESSER-harness` on `arm/agent-harness`, `HEAD` = `271e7e66e` (the hardening pass, committed locally, not pushed). The step-up tickets are uncommitted: 56 tracked core files, the editor submodule (3 modified, 1 new test) and 22 untracked paths, the new tests of the ticket table among them. The table below lists the earlier pass's new files, now committed. Before touching code:

```sh
. venv/bin/activate
git status --short                       # tracked edits + untracked new files
git -C besser/utilities/web_modeling_editor/frontend status --short
python -m pytest tests/ -n auto -q       # whole tree: tests/generators pins the agent tool list
ruff check besser/ && lint-imports && python docs/check_docs.py --offline
python -m tests.spec_driven_agent.scripts.benchmark_shelf
python -m tests.spec_driven_agent.scripts.benchmark_shelf --reject-context
```

On Linux, rebuild and run the verification image from `harness-baselines/linux-verify/` (`run.sh` steps `a` full tree, `b` sandbox files, `c` web app, `d` Shelf and benchmark tests, `e` lifecycle repeats). When scoring, keep the repository checkout and its editable install outside the top-level directory of the workspace being scored: the sandbox hides that directory, and a first attempt with both under `/work` produced a bogus `probe_error`.

| New in the earlier pass | Purpose |
| --- | --- |
| `besser/spec_driven_agent/agent/model_inspection.py` | `read_model`, `model_recap`, `inspect_model` |
| `tests/spec_driven_agent/scripts/benchmark_shelf.py`, `benchmark_clinic.py` | Offline, comparison and live benchmarks |
| `tests/spec_driven_agent/test_harness_*.py`, `.../backend/spec_driven/test_harness_lifecycle.py` | This pass's audit regressions |
| `tests/spec_driven_agent/test_benchmark_live.py`, `test_benchmark_tasks.py` | Benchmark CLI and scorer calibration |
| `besser/spec_driven_agent/ENGINEERING.md` | This record (linked from the agent's `README.md`) |

Rules that bit this pass:

* A new agent tool also changes the registry snapshot.
* A change to a client-visible event needs `sse_events.py`, the editor's `types.ts` and `npm run api:generate` in the submodule.
* Run the full tree, not only the agent suites, before calling a change done.
* Run the suites on Linux with bubblewrap before calling lifecycle work done: the resume race only showed there.
* Keep the repository outside the scored workspace's top-level directory.

## Known limits

* Live evidence is one provider (Anthropic), two models, two small backend tasks, 2 to 7 runs per cell. Anthropic cost is a catalog estimate; usage-less replies are counted as estimated.
* Linux verification used a privileged local container: it covers the bubblewrap code paths, not a production deployment's isolation (non-privileged container, real egress policy). The 6 private-network tests need `pasta` and were not run. This includes S05's OOM priority and S19's per-process limits: proven only there, not in a non-privileged image (S51).
* `/health` reports `unavailable` without saying why; the reason is only in the server log (no internal listener). The run-store lock needs `fcntl` (on Windows it is skipped with a warning).
* The tier kill switch is a file each process reads at run start; it refuses new runs and never stops a run in progress.
* An unknown finding prefix raises only under pytest; in production it becomes a logged, not-confirmed warning (S21).
* The test network guard covers `tests/spec_driven_agent` only, and benchmark rows carry no sha, dirty or model stamps yet (S02).
* The request guard reaches the socket through private attributes of the SDKs' httpx/httpcore connection pools (`_guard_requests`). If an SDK upgrade changes that layout, a warning is logged and only streams stay stoppable; the `test_run_deadline.py` regressions above then fail and flag it.
* Not interruptible: DNS resolution and TCP connect, bounded by the connect timeout. Phase 3 repair stays non-streaming (moving it to `chat_stream` would change its requests), so a repair reply that takes more than the 300 s SDK read timeout to generate still times out and is retried. Streaming over TLS is not separately tested (the TLS regression covers a call waiting for headers).
* The resume response opens only after the checkpoint is accepted; the client sees no frame before that. During the previous attempt's clean-up a resume gets 409 and must retry.
* The idempotency map is per process: a retry that lands on another process starts a second run. On the keyless free tier the binding is the request body alone.
* After a divergent stream retry the editor's text stops short of the final reply (never repeated).
* Run ids are the only authority for run-scoped operations and travel in URL paths and request bodies.
* Editor: `i18n:validate` fails on about 155 pre-existing missing keys per locale; `npm ci` fails at the pin.
* Housekeeping: one audit agent deleted about 33 unrelated `besser_probe_*` scratch directories in the system temp dir during its cleanup (validator work directories, no project data).

## Decisions for the maintainer

| Question | Recommendation |
| --- | --- |
| 1. Should a run belong to an authenticated user rather than to whoever holds its id? | Yes for any shared deployment: bind runs to a session or account at start and check it on status, replay, download, cancel, resume, modify seed, preview and push; keep the id as a lookup key only. Needs a product decision on anonymous and keyless use |
| 2. Should a run with unconfirmed findings or an unstartable runtime read `completed_unverified`? | Keep the current policy (`completed` + `notConfirmedCount` / `checksOff` / stop message) unless users misread it; if changed, change `run_record.py` and the two upstream tests together and say so in `runs.rst` |
| 3. Authorise a live budget for the Sonnet/Opus comparison, and separately an equal-budget head-to-head against another harness via `--prepare` / `--score` | Approve the first at the command above ($15 total cap); run the head-to-head only after it, on a Linux worker with bubblewrap, with the same model, caps and scorer |

## Prioritized remaining work

Rankings follow this pass's evidence. Re-rank with live traces. Step 0: the hardening pass is committed locally (`7ae04e1d6`, `271e7e66e`); commit the step-up tickets, push, and open the core and editor pull requests against `development` / `develop`. Ticket ids refer to `harness-out/STEP-UP-PLAN.md`.

| Order and acceptance criterion | Expected benefit | Effort / continuing cost / regression risk |
| --- | --- | --- |
| 1. E0 committed baseline (S12): Shelf and Clinic × Sonnet/Opus × 3, workspaces kept, stamped rows (S02 stamp columns first), ≤$15. The first live comparison ran (Live runs above); E0 is the baseline the behaviour changes are measured against | Unblocks S15, S16, S22, S24, S26, S30, S31, S35 and the E0 half of S04 | Low / per-run spend / none to code |
| 2. Evaluate natural-language-to-model separately (Modeling Agent) with its own scored corpus and a live model, before attributing end-to-end failures to the harness | Separates modeling errors from code-generation errors | Medium / per-run spend / low |
| 3. Two-identity end-to-end lifecycle fixture across editor, modeling service and worker: subscribe, cancel, download, resume, modify seed, push. Assert the chosen ownership policy | Catches integration and authority failures unit suites cannot | Medium / low / low; policy needs decision 1 |
| 4. Production-like isolation check: the worker image in a non-privileged container with the real egress policy, `pasta` installed, sandbox suites and Shelf `--score` (S51, then S06, S20 and the non-privileged proofs of S05 and S19) | Confirms isolation where it is deployed, not only the code paths | Low to medium / low / low |
| 5. Cross-process idempotency store (SQLite beside the run store) | Retries across workers no longer start duplicate runs | Medium / low / low |
| 6. Equal-budget head-to-head against another harness with `--prepare` / `--score` (decision 3) | Comparative evidence at equal spend | Medium / per-run spend / none to code |
| 7. Trial bounded read-only delegation only against a corpus of single-agent failures, child work counted in the parent budget, compared at equal spend | Unknown until measured | Medium to high / medium / medium |
| 8. Execute the judge's partial counterexamples through the existing API probe (`test_api` scenario machinery) where the run has one: a counterexample that passes on the app clears the partial, one that fails confirms it as an observed failure. Today they are checked for shape only, never run | A partial blocks on evidence, not on a judgment | Medium / low / low |
| 9. Next router and runner batch, deferred for file and lane capacity: S10 public trace id, S23 typed shutdown cause, S07 key-fallback half, S32, and S18 per-IP cap once D9 names the trusted proxy | Closes the control-plane tickets that need no spend | Medium / low / low to medium |
