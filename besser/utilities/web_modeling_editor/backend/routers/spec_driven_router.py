"""Spec-Driven Generation Router.

Server-Sent Events endpoint that drives ``besser.spec_driven_agent.LLMOrchestrator``
and streams phase markers, tool calls, text deltas, cost ticks, and a
final download URL back to the browser.

Security caveat
---------------
The LLM's shell tool (``run_command``) is off unless the process starts
with ``BESSER_LLM_ENABLE_SHELL_TOOLS``; when enabled, each command runs in a
per-run bubblewrap sandbox (``spec_driven_agent/execution/sandbox.py``) and
fails closed if the sandbox cannot start. Generated code is still
model-authored: anything copied out of a run workspace (download, seed,
GitHub push) drops symlinks rather than following them.

The user's API key is accepted only in the JSON POST body, never via
URL, query string, or headers. It is never logged, never echoed in SSE
events, and never stored on disk.
"""

# No ``from __future__ import annotations`` here: FastAPI resolves string
# annotations against a decorated endpoint's ``__globals__``, which
# ``handle_endpoint_errors``' wrapper points at the decorator module.
import asyncio
import hashlib
import hmac
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from typing import AsyncGenerator, AsyncIterator, Awaitable, Callable, Optional

import httpx
from fastapi import APIRouter, Depends, File, Header, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from besser.spec_driven_agent.planning.model_change import compare_with_base, compare_with_recipe
from besser.utilities.web_modeling_editor.backend.models.spec_driven import (
    ImportGeneratedCodeResponse,
    ImportGitHubRunRequest,
    ImportGitHubRunResponse,
    PushSmartToGitHubRequest,
    PushSmartToGitHubResponse,
    RunModelResponse,
    RunPrincipalResponse,
    SmartGenerateRequest,
    SmartPreviewRequest,
    SmartPreviewResponse,
    SpecDrivenConfigResponse,
)
from besser.utilities.web_modeling_editor.backend.routers.auth import require_lab_user
from besser.utilities.web_modeling_editor.backend.routers.error_handler import (
    handle_endpoint_errors,
)
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings, is_demo_token
from besser.utilities.web_modeling_editor.backend.dependencies import (
    GitHubSessionsDep,
    OptionalLabServiceDep,
    RunPrincipalDep,
    SettingsDep,
    SpecDrivenRuntimeDep,
)
from besser.utilities.web_modeling_editor.backend.services.lab.access import LabUser
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    DurableRunManager,
    RunRecord,
    SmartGenerationRunner,
    SpecDrivenRuntime,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    assemble_models_from_project,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.preview import (
    build_preview,
)
# Underscored names below are shared on purpose; tests patch them by name.
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    _locate_run_temp_dir,
    archived_recipe_text,
    modify_base,
    run_download_dir,
    run_updated_project_export,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import ServerStopping
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import switched_off_tiers
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_access
from besser.utilities.workspace_fs import open_plain
from besser.utilities.web_modeling_editor.backend.services.spec_driven.github_sync import (
    MAX_GENERATED_CODE_BYTES,
    import_generated_code,
    import_run_from_github,
    push_run_to_github,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import UpstreamError
from besser.utilities.web_modeling_editor.backend.routers.github_oauth import (
    get_user_token,
)
from besser.utilities.web_modeling_editor.backend.routers.github_deploy_api import (
    _github_status_error,
    _sanitize_repo_name,
)
from besser.spec_driven_agent.providers.llm_client import DEFAULT_MODELS as _LLM_DEFAULT_MODELS
from besser.spec_driven_agent.providers.llm_client import default_model as _llm_default_model
from besser.llm.catalog import load_model_catalog
from besser.spec_driven_agent.providers.llm_client import (
    free_pilot_model,
    free_tier_available,
    free_tier_model,
    free_tier_model_ids,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/besser_api", tags=["spec-driven"])
_MAX_SQLITE_SEQUENCE = (1 << 63) - 1

_DOWNLOAD_CHUNK_SIZE = 65536
# A run's clean-up (removing installed dependencies) takes a few seconds.
_CLEAN_UP_RETRY_AFTER_SECONDS = 5
# An operator switched a tier off; nothing says when it comes back, so ask clients to wait a while.
_TIER_DISABLED_RETRY_AFTER_SECONDS = 600
# The process is stopping for a restart or deploy, which takes well under a minute.
_SHUTDOWN_RETRY_AFTER_SECONDS = 30

# Any character that could break a Content-Disposition header if naively
# interpolated (CR, LF, double quote, backslash, control chars) is
# replaced with a single underscore. Since file names come from
# LLM-generated output directories, we cannot trust them.
_UNSAFE_FILENAME_RE = re.compile(r"[^\w\-. ()\[\]]+")


def _safe_attachment_filename(filename: str, fallback: str) -> str:
    """Produce a Content-Disposition-safe ASCII filename.

    Strips newlines, CR, double quotes, backslashes, and any other
    character that could be used to split the HTTP header line or
    inject another directive. If the sanitised filename ends up empty
    (e.g. an LLM produced a filename consisting entirely of CJK
    characters), falls back to ``fallback``.
    """
    candidate = (filename or "").strip()
    candidate = _UNSAFE_FILENAME_RE.sub("_", candidate)
    candidate = candidate.strip("._ ")
    if not candidate:
        return fallback
    # Cap the length so a ludicrously long LLM filename can't bloat the
    # header. 120 chars matches common filesystem limits.
    return candidate[:120]


async def _stream_with_slot_release(
    inner: AsyncGenerator[bytes, None],
    runtime: SpecDrivenRuntime,
    run_reservation: Optional[tuple[str, asyncio.Event]] = None,
    after_release: Optional[Callable[[], Awaitable[None]]] = None,
    client: Optional[str] = None,
) -> AsyncIterator[bytes]:
    """Yield from an SSE generator and return its concurrency slot
    when the stream ends, regardless of outcome.

    Used for both /spec-driven/generate and /spec-driven resume. The slot is
    always acquired by the caller before entering this wrapper; we
    only care about release semantics (happy path, error, or client
    disconnect — ``finally`` covers all three).
    """
    import traceback as _tb

    from besser.utilities.web_modeling_editor.backend.services.spec_driven.incidents import (
        record_incident,
    )
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.sse_events import (
        ErrorEvent,
        format_sse,
    )

    # Run context comes from the start frame; error frames don't carry it.
    run_ctx: dict = {}

    def _frame_payload(frame: bytes) -> dict:
        data_line = next(
            (ln for ln in frame.split(b"\n") if ln.startswith(b"data:")), None,
        )
        return json.loads(data_line[5:].decode("utf-8")) if data_line else {}

    def _sniff_frame(frame: bytes) -> None:
        """Persist every user-facing SSE error event as an incident."""
        try:
            if b"event: start" in frame:
                payload = _frame_payload(frame)
                run_ctx.update(
                    run_id=payload.get("runId"),
                    provider=payload.get("provider"),
                    model=payload.get("llmModel"),
                )
            elif b"event: error" in frame:
                payload = _frame_payload(frame)
                record_incident(
                    kind="sse_error",
                    code=payload.get("code"),
                    message=payload.get("message"),
                    **run_ctx,
                )
        except Exception:
            pass

    try:
        async for frame in inner:
            _sniff_frame(frame)
            yield frame
    except Exception as exc:
        # An exception escaping the run generator used to close the SSE
        # stream with NO final event — the client showed "stream closed
        # before reporting a final result" and the traceback died with
        # the container logs. Record it AND tell the client honestly.
        tb = _tb.format_exc()
        logger.exception("Run stream crashed without a final event")
        record_incident(
            kind="stream_crash",
            message=str(exc),
            traceback_text=tb,
            **run_ctx,
        )
        try:
            yield format_sse(
                ErrorEvent(code="INTERNAL", message="Internal server error")
            )
        except Exception:
            logger.exception("Could not deliver the terminal error frame")
    finally:
        # Closing the runner waits for its worker to stop, so the slot is free
        # only once nothing spends on it any more.
        await inner.aclose()
        runtime.slots.release()
        runtime.client_slots.release(client)
        if run_reservation is not None:
            # Finished: a cancel now answers not_found, a resume still waits for the clean-up.
            runtime.active_runs.mark_cleaning_up(*run_reservation)
        # On its own: slow clean-up holds neither the slot nor the run's status.
        runtime.spawn(_release_run_after_cleanup(runtime, run_reservation, after_release))


async def _release_run_after_cleanup(
    runtime: SpecDrivenRuntime,
    run_reservation: Optional[tuple[str, asyncio.Event]],
    after_release: Optional[Callable[[], Awaitable[None]]],
) -> None:
    """Run the clean-up, then free the run id.

    The clean-up rewrites the workspace (installed dependencies, the checkpoint),
    so the run id, which a resume must reserve, stays taken until it is done.
    """
    try:
        if after_release is not None:
            await after_release()
    except Exception:
        # Nothing awaits this task: without this the error is only asyncio's
        # "Task exception was never retrieved".
        logger.exception(
            "Run %s: clean-up after the stream failed",
            run_reservation[0] if run_reservation is not None else "(unreserved)",
        )
    finally:
        if run_reservation is not None:
            await runtime.active_runs.release(*run_reservation)


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/generate  (SSE stream)
# ---------------------------------------------------------------------

# ``Idempotency-Key`` -> ``(run_id, fingerprint, created_at)`` lives on the
# runtime. Starting a run is a non-idempotent POST, and behind a TLS-inspecting
# proxy that is exactly the request that fails ("Failed to fetch", no run to
# reconnect to). A client-generated key makes the retry attach to the run the
# first attempt started. A key replays a run only to the same request with the
# same credential (the fingerprint), so a key alone never hands over a run.
# In-process and best-effort on purpose: a missed hit costs one duplicate run,
# not corruption, and the durable store stays the source of truth.
# Only the TTL frees a key: evicting one under pressure would let anyone push a
# victim's key out with a flood of fresh ones. A start refused before any work
# forgets its key (nothing to replay), and a start that finds every slot taken
# runs without one (``_record_idempotency_key``).
_IDEMPOTENCY_TTL_SECONDS = 900
# Far above the starts one process sees in the TTL; bounds memory if a client floods keys.
_IDEMPOTENCY_MAX_KEYS = 10_000


def _prune_idempotency_keys(keys: dict[str, tuple[str, str, float]], now: float) -> None:
    for key, (_, _, created_at) in list(keys.items()):
        if now - created_at > _IDEMPOTENCY_TTL_SECONDS:
            keys.pop(key, None)


def _record_idempotency_key(runtime: SpecDrivenRuntime, key: str, run_id: str, fingerprint: str) -> bool:
    """Claim ``key`` for ``run_id``; False when every slot holds a key inside its TTL.

    Call under ``runtime.idempotency_lock``. The first start of a full spell is
    logged at warning with the running count; the start itself goes ahead.
    """
    now = time.time()
    _prune_idempotency_keys(runtime.idempotent_runs, now)
    if len(runtime.idempotent_runs) >= _IDEMPOTENCY_MAX_KEYS:
        runtime.idempotency_keys_not_recorded += 1
        if not runtime.idempotency_map_full:
            runtime.idempotency_map_full = True
            logger.warning(
                "Idempotency-Key map full (%d keys inside their TTL): this start runs without "
                "replay on retry; %d start(s) so far not recorded",
                len(runtime.idempotent_runs), runtime.idempotency_keys_not_recorded,
            )
        return False
    runtime.idempotency_map_full = False
    runtime.idempotent_runs[key] = (run_id, fingerprint, now)
    return True


def _request_fingerprint(request: SmartGenerateRequest, secret: bytes) -> str:
    """Keyed hash of the canonical request body and of its credentials.

    The body's secrets serialise masked, so the API key and demo token are
    hashed separately; neither is stored, only this digest.
    """
    body = json.dumps(request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    digest = hmac.new(secret, body.encode("utf-8"), hashlib.sha256)
    for credential in (request.resolved_api_key(), request.resolved_demo_token()):
        raw = credential.encode("utf-8")
        digest.update(b"\0" + str(len(raw)).encode("ascii") + b":" + raw)
    return digest.hexdigest()


def _require_demo_token(request: SmartGenerateRequest) -> None:
    """Reject a ``sponsored``-tier run that does not carry the demo secret.

    The sponsored tier spends the ORG's credits (endpoint + token live in
    server env), so without this check any caller could POST
    ``provider: "sponsored"`` and use our key as an open API proxy. Demo links
    carry the secret as ``?demo=<token>``.

    Fails CLOSED: an unset ``BESSER_DEMO_TOKEN`` refuses every sponsored run,
    so a half-finished env edit cannot leave the tier open. The message never
    says which half was wrong.

    Compared as bytes: ``compare_digest`` raises TypeError on a non-ASCII
    ``str``, which would turn a junk token into a 500 instead of a 403.
    """
    if request.provider != "sponsored":
        return
    if not is_demo_token(request.resolved_demo_token()):
        logger.warning("Rejected a sponsored-tier run without a valid demo token")
        raise HTTPException(
            status_code=403,
            detail="The sponsored tier is not available on this server.",
        )


def _refuse_on_lab(settings: BackendSettings) -> None:
    """A BESSER Lab instance starts no Spec-Driven run: 404, as the lab routes answer elsewhere.

    The lab's proxy sends ``/spec-driven/`` to the lab backend (its runs share the cancel route), and a run
    asks for no sign-in, so any visitor could otherwise start one beside the lab's working copy.
    """
    if settings.lab_enabled:
        raise HTTPException(status_code=404, detail="Not Found")


def _lab_user_on_lab(
    settings: SettingsDep,
    github_sessions: GitHubSessionsDep,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session"),
) -> Optional[LabUser]:
    """On a BESSER Lab instance, a run route needs an allowed lab user, as the lab routes do; elsewhere None.

    Every run there is a lab run: its events hold the model's text, file paths and check results.
    """
    if settings.lab_enabled:
        return require_lab_user(settings, github_sessions, github_session)
    return None


# The run routes: on a lab, the ``X-GitHub-Session`` of an allowed login (401 / 403 otherwise).
_LAB_RUN_ACCESS = [Depends(_lab_user_on_lab)]


def _refuse_switched_off_tier(request: SmartGenerateRequest, settings) -> bool:
    """Read the tier kill switch now; 503 when it switched off the request's keyless tier.

    Returns whether it switched the shell off, which the run then starts without.
    """
    switched_off = switched_off_tiers(settings)
    if request.provider in switched_off:
        logger.warning("Refused a %s-tier run: the tier is switched off", request.provider)
        raise HTTPException(
            status_code=503,
            detail={"code": "tier_disabled", "tier": request.provider},
            headers={"Retry-After": str(_TIER_DISABLED_RETRY_AFTER_SECONDS)},
        )
    return "shell" in switched_off


def _server_stopping_error() -> HTTPException:
    """503 for a run start that reaches a process shutting down (``DurableRunManager.shut_down``)."""
    logger.warning("Refused a run start: the server is shutting down")
    return HTTPException(
        status_code=503,
        detail="The server is restarting and starts no new run. Retry in a minute.",
        headers={"Retry-After": str(_SHUTDOWN_RETRY_AFTER_SECONDS)},
    )


def _require_run_access(
    runtime: SpecDrivenRuntime, settings, run_id: str, principal: Optional[str], action: str,
) -> None:
    """Refuse with the 404 of an unknown run unless ``principal`` owns ``run_id``.

    In ``log`` mode (``BESSER_RUN_ACCESS_MODE``) a mismatch is only logged and counted. A BESSER Lab instance
    checks none: its runs have no run principal, and every route that takes a run id needs an allowed lab
    user there (``_LAB_RUN_ACCESS``), while Spec-Driven runs are refused (``_refuse_on_lab``).
    """
    if settings.lab_enabled:
        return
    if not run_access.allows(run_id, principal, action, mode=settings.run_access_mode,
                             counts=runtime.run_access_mismatches):
        raise HTTPException(status_code=404, detail="Spec-driven run not found")


def _acquire_client_slot(runtime: SpecDrivenRuntime, http_request: Request) -> Optional[str]:
    """Count a run against its client (``BESSER_LLM_MAX_CONCURRENT_RUNS_PER_CLIENT``); 429 when it has its share.

    Returns the client to release later; None while the per-client cap is off
    (no ``BESSER_TRUSTED_PROXIES``).
    """
    client = runtime.client_slots.client_of(
        http_request.client.host if http_request.client else None,
        ",".join(http_request.headers.getlist("x-forwarded-for")),
    )
    if not runtime.client_slots.try_acquire(client):
        raise HTTPException(
            status_code=429,
            detail=(
                "You already have the most spec-driven runs in flight from your address that this server "
                "allows. Retry when one of them has finished."
            ),
        )
    return client


def _run_stream_response(
    durable_runs: DurableRunManager, run_id: str, after_sequence: int = 0,
) -> StreamingResponse:
    return StreamingResponse(
        durable_runs.subscribe(run_id, after_sequence=after_sequence),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            # Disable response buffering in proxies (nginx, Render, etc.)
            # so events reach the browser in near-real-time.
            "X-Accel-Buffering": "no",
            "X-BESSER-Run-Id": run_id,
        },
    )


@router.post("/spec-driven/generate", response_class=StreamingResponse)
async def smart_generate(
    request: SmartGenerateRequest,
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    http_request: Request,
    principal: RunPrincipalDep = None,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> StreamingResponse:
    """Stream an LLM-orchestrated code generation run as SSE events.

    Emits events in order: ``start`` → zero or more of
    ``phase`` / ``tool_call`` / ``text`` / ``cost`` / ``model_update``
    (mid-run outage-fallback model switch) → optional
    ``error(COST_CAP|TIMEOUT)`` warning → terminal ``done`` (carrying a
    ``downloadUrl``) or terminal ``error``.

    The ``api_key`` field in the request body is a ``SecretStr`` and is
    never logged, never echoed in events, and never stored. The download
    URL returned in the ``done`` event can be fetched repeatedly until the
    archive TTL sweep removes the output (``BESSER_LLM_ARCHIVE_TTL_SECONDS``);
    after that ``/spec-driven/download/{runId}`` returns 404.

    A retry carrying the same ``Idempotency-Key`` replays the run the key
    started, but only for the same request body and API key; the key reused
    for a different request is refused with 422.

    The run belongs to the ``X-BESSER-Principal`` of this request; a modify
    run's ``base_run_id`` must belong to it too (``BESSER_RUN_ACCESS_MODE``).
    """
    _refuse_on_lab(settings)
    # Authorisation before anything is allocated: a sponsored-tier run spends
    # the org's own credits and needs the demo secret.
    _require_demo_token(request)
    if request.base_run_id:
        _require_run_access(runtime, settings, request.base_run_id, principal, "generate")
    if principal is None and settings.run_access_mode == "enforce":
        # Nobody could follow, download or push the run it would start.
        raise HTTPException(
            status_code=401,
            detail="This request names no principal (X-BESSER-Principal). Reload the editor and start the run again.",
        )

    # A retried start must attach to the original run, not spawn a second
    # one. Checked before the slot is acquired so a retry cannot 429 against
    # the very run it is trying to rejoin.
    idem_key = (idempotency_key or "").strip()[:200]
    fingerprint = _request_fingerprint(request, runtime.idempotency_secret) if idem_key else ""
    if idem_key:
        async with runtime.idempotency_lock:
            _prune_idempotency_keys(runtime.idempotent_runs, time.time())
            known = runtime.idempotent_runs.get(idem_key)
            if known is not None:
                existing_run_id, known_fingerprint, _ = known
                if runtime.durable_runs.get_run(existing_run_id) is None:
                    # The run aged out of the store; let this request start a
                    # fresh one under the same key.
                    runtime.idempotent_runs.pop(idem_key, None)
                elif not hmac.compare_digest(known_fingerprint, fingerprint):
                    # Not a retry of that start: refuse without naming its run.
                    logger.warning("Refused an Idempotency-Key reused for a different request")
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "This Idempotency-Key was already used for a different request. "
                            "Send a new key for a new run."
                        ),
                    )
                else:
                    # The key and body are client-chosen: only the run's principal rejoins it.
                    _require_run_access(runtime, settings, existing_run_id, principal, "generate")
                    logger.info(
                        "Idempotent retry for run %s — replaying from sequence 0",
                        existing_run_id,
                    )
                    return _run_stream_response(runtime.durable_runs, existing_run_id)

    # A retry above may still rejoin its run; nothing new starts once the process is stopping.
    if runtime.durable_runs.stopping:
        raise _server_stopping_error()
    # The operator's kill switch, read at every start (a retry above rejoins a run already started).
    shell_switched_off = _refuse_switched_off_tier(request, settings)

    # Reserve a concurrency slot BEFORE allocating any resources.
    # ``slots.try_acquire`` is non-blocking: the client sees an
    # immediate 429 when the server is saturated, never a hung SSE
    # stream. The wrapper around the stream returns the slot on exit.
    client = _acquire_client_slot(runtime, http_request)
    if not runtime.slots.try_acquire():
        runtime.client_slots.release(client)
        raise HTTPException(
            status_code=429,
            detail=(
                "Too many spec-driven generation runs are in flight right now. "
                "Retry in a moment."
            ),
        )

    # Incremental modify: when the request carries mode="modify" and a
    # base_run_id, the runner seeds this run's workspace from that previous
    # run's files and edits them in place (falling back to from-scratch if
    # the base has expired). Both fields default to the from-scratch path.
    run_id = uuid.uuid4().hex
    if idem_key:
        # Claim the key with this run id BEFORE the run starts, so a retry
        # that arrives while startup is still in flight waits for this run
        # rather than opening a second one.
        async with runtime.idempotency_lock:
            if not _record_idempotency_key(runtime, idem_key, run_id, fingerprint):
                idem_key = ""
    cancel_event = await runtime.active_runs.reserve(run_id)
    if cancel_event is None:  # UUID collision is fantastically unlikely.
        runtime.slots.release()
        runtime.client_slots.release(client)
        if idem_key:
            async with runtime.idempotency_lock:
                runtime.idempotent_runs.pop(idem_key, None)
        raise HTTPException(status_code=409, detail="Generated run ID is already active")
    run_access.record_owner(run_id, principal)

    runner = SmartGenerationRunner(
        request,
        runtime=runtime,
        run_id=run_id,
        reserved_cancel_event=cancel_event,
        base_run_id=request.base_run_id,
        mode=request.mode,
        shell_switched_off=shell_switched_off,
    )

    async def after_release() -> None:
        if idem_key and runner.refused_before_work:
            # Refused before any work: a retry has nothing to rejoin.
            async with runtime.idempotency_lock:
                if runtime.idempotent_runs.get(idem_key, ("",))[0] == run_id:
                    runtime.idempotent_runs.pop(idem_key, None)
        await runner.release_disk()

    source = _stream_with_slot_release(
        runner.generate_and_stream(),
        runtime,
        run_reservation=(run_id, cancel_event),
        after_release=after_release,
        client=client,
    )
    try:
        await runtime.durable_runs.start(
            run_id,
            source,
            cancel=cancel_event.set,
            on_abandoned=(
                cancel_event.set if settings.llm_cancel_abandoned_runs else None
            ),
            resume_available=lambda: _locate_run_temp_dir(run_id) is not None,
            disconnect_grace_seconds=settings.llm_disconnected_grace_seconds,
        )
    except Exception as exc:
        await runtime.active_runs.release(run_id, cancel_event)
        runtime.slots.release()
        runtime.client_slots.release(client)
        if idem_key:
            async with runtime.idempotency_lock:
                runtime.idempotent_runs.pop(idem_key, None)
        if isinstance(exc, ServerStopping):  # the shutdown began after the check above
            raise _server_stopping_error() from None
        raise
    return _run_stream_response(runtime.durable_runs, run_id)


# ---------------------------------------------------------------------
# Durable run status + event replay
# ---------------------------------------------------------------------


@router.get("/spec-driven/runs/{run_id}", dependencies=_LAB_RUN_ACCESS)
async def get_smart_run_status(
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    run_id: str = Path(..., pattern=r"^[a-f0-9]{32}$"),
) -> dict:
    """Return durable lifecycle metadata without exposing request secrets."""
    _require_run_access(runtime, settings, run_id, principal, "status")
    record = runtime.durable_runs.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Spec-driven run not found")
    return record.to_api_dict()


def _run_with_events(runtime: SpecDrivenRuntime, run_id: str) -> RunRecord:
    """The run's record; 404 when unknown, 410 when the sweep already deleted its events."""
    record = runtime.durable_runs.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Spec-driven run not found")
    if runtime.durable_runs.store.events_swept(run_id):
        raise HTTPException(status_code=410, detail="The events of this run have expired")
    return record


@router.get("/spec-driven/runs/{run_id}/events.json", dependencies=_LAB_RUN_ACCESS)
async def poll_smart_run_events(
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    run_id: str = Path(..., pattern=r"^[a-f0-9]{32}$"),
    after: int = Query(default=0, ge=0, le=_MAX_SQLITE_SEQUENCE),
    limit: int = Query(default=250, ge=1, le=1000),
) -> dict:
    """Polling transport for the durable event log — the proxy-safe fallback.

    A TLS-intercepting corporate proxy buffers the
    response body before releasing it, which an SSE stream never finishes
    producing: either the headers are held so the fetch never settles, or the
    connection is torn down ("Failed to fetch"). REST and the agent WebSocket
    are unaffected because both terminate.

    So this returns the same events as a *short, terminating* JSON response the
    proxy can buffer normally. The durable store assigns sequence numbers before
    any subscriber sees a frame, so polling and streaming share one cursor:
    pass the last sequence you saw as ``after``.

    ``events[].data`` is the decoded SSE payload, so a client can feed these to
    the same reducer it feeds streamed events. ``hasMore`` says to come straight
    back, ``status``/``terminalEvent`` say when to stop.
    """
    _require_run_access(runtime, settings, run_id, principal, "events")
    record = _run_with_events(runtime, run_id)
    # A poller is present: it holds off the abandonment cancel like a stream does.
    runtime.durable_runs.touch(run_id)

    stored = runtime.durable_runs.store.events_after(run_id, after, limit=limit)
    events = [
        {
            "sequence": item.sequence,
            "event": item.event_type,
            "data": item.payload,
        }
        for item in stored
    ]
    cursor = events[-1]["sequence"] if events else after
    return {
        **record.to_api_dict(),
        "events": events,
        "cursor": cursor,
        # A full page almost always means more is waiting; the poller should
        # loop immediately instead of sleeping through its interval.
        "hasMore": len(stored) >= limit,
    }


@router.get("/spec-driven/runs/{run_id}/events", response_class=StreamingResponse, dependencies=_LAB_RUN_ACCESS)
async def stream_smart_run_events(
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    run_id: str = Path(..., pattern=r"^[a-f0-9]{32}$"),
    after: int = Query(default=0, ge=0, le=_MAX_SQLITE_SEQUENCE),
    last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    """Replay events after a sequence, then follow the live producer.

    ``after`` supports the fetch-based frontend. ``Last-Event-ID`` keeps the
    endpoint compatible with native EventSource clients. The larger valid
    cursor wins, preventing a stale query value from replaying duplicates.
    """
    _require_run_access(runtime, settings, run_id, principal, "events")
    _run_with_events(runtime, run_id)

    cursor = after
    if last_event_id:
        try:
            parsed_event_id = int(last_event_id)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid Last-Event-ID")
        if not 0 <= parsed_event_id <= _MAX_SQLITE_SEQUENCE:
            raise HTTPException(status_code=422, detail="Invalid Last-Event-ID")
        cursor = max(cursor, parsed_event_id)

    return StreamingResponse(
        runtime.durable_runs.subscribe(run_id, after_sequence=cursor),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-BESSER-Run-Id": run_id,
        },
    )


# ---------------------------------------------------------------------
# GET /besser_api/spec-driven/config
# ---------------------------------------------------------------------


def _free_tier_model_choices() -> list[dict]:
    """The free-tier models a request may explicitly pick between.

    Exactly the server-configured allowlist, in preference order: the primary
    (default), any extra models sharing the primary endpoint
    (``BESSER_FREE_LLM_ALT_MODELS`` — e.g. ``poolside/laguna-s-2.1-free``,
    which unlike the primary advertises no daily request quota), and, when a
    distinct fallback endpoint is configured, the fallback's model. Empty when
    the free tier itself is not configured.

    The list is deliberately flat: the frontend renders it verbatim, so adding
    a free model is a server-env change with no frontend deploy. What the ids
    do NOT carry is which endpoint serves them — that pairing lives in
    ``create_llm_client``, where an alt id resolves to the primary base
    URL + token and the fallback id to its own.
    """
    return [{"id": model, "default": index == 0} for index, model in enumerate(free_tier_model_ids())]


@router.get("/spec-driven/config", response_model=SpecDrivenConfigResponse)
async def smart_gen_config(settings: SettingsDep) -> dict:
    """Expose the server's current spec-driven generation configuration.

    The frontend reads this once at app startup (or before rendering
    the preview screen) so it can show the real hard caps in tooltips,
    clamp its own input fields to the server's limits, and surface
    whether tracing/checkpointing are on at this deploy.

    Nothing here is a secret — everything exposed is either a public
    cap or a feature flag. API keys and run IDs are never returned.
    """
    return {
        "caps": {
            "max_cost_usd_hard_cap": settings.llm_max_cost_usd_hard_cap,
            "max_runtime_seconds_hard_cap": settings.llm_max_runtime_seconds_hard_cap,
            "max_turns_hard_cap": settings.llm_max_turns_hard_cap,
            "default_max_cost_usd": settings.llm_default_max_cost_usd,
            "default_max_runtime_seconds": settings.llm_default_max_runtime_seconds,
            "default_max_turns": settings.llm_default_max_turns,
        },
        "download_ttl_seconds": settings.llm_download_ttl_seconds,
        "archive_ttl_seconds": settings.llm_archive_ttl_seconds,
        "cost_emitter_interval_seconds": settings.llm_cost_emitter_interval_seconds,
        "concurrency": {
            "max_concurrent_runs": settings.llm_max_concurrent_runs,
        },
        "features": {
            "tracing_enabled": settings.llm_enable_tracing,
            "checkpointing_enabled": settings.llm_enable_checkpointing,
            "resume_enabled": settings.llm_enable_checkpointing,
            "toolchain_validation_enabled": settings.llm_enable_toolchain_validation,
            # False on any deploy that has not opted in. Reported so a local/on-prem operator can confirm from outside
            # the process that BESSER_LLM_ENABLE_SHELL_TOOLS actually took
            # effect - it is a process-start env var, never a request field.
            "shell_tools_enabled": settings.llm_enable_shell_tools,
            "per_write_diagnostics_enabled": settings.llm_per_write_diagnostics,
            "durable_runs_enabled": True,
            "event_replay_enabled": True,
            "cancel_abandoned_runs": settings.llm_cancel_abandoned_runs,
            "disconnected_grace_seconds": settings.llm_disconnected_grace_seconds,
            "finish_now_enabled": True,
        },
        "supported_providers": ["anthropic", "openai", "mistral", "nebius"],
        # The key dialog's providers and models, from the model catalog
        # (BESSER_MODEL_CATALOG). Gateway endpoints and rates stay server-side.
        "providers": load_model_catalog().public_providers(),
        # Per-provider default model names, sourced from the LLM client
        # layer (the model catalog's default, else the built-in one).
        "default_models": {p: _llm_default_model(p) for p in _LLM_DEFAULT_MODELS},
        # Keyless free tier (server-hosted open-weight model). The frontend
        # shows the "Free" option only when ``available`` is true, so a deploy
        # without the endpoint configured never offers a button that 500s.
        "free_tier": {
            "available": free_tier_available(),
            "model": free_tier_model() or None,
            # The model ids a free-tier request may explicitly choose between.
            # The server honors exactly these ids (anything else pins to the
            # default): the primary (default), any alt models on the primary
            # endpoint, and the fallback endpoint's model when configured.
            "models": _free_tier_model_choices(),
            # The model a study session (?study=<label> or ?pilot=<label>) pre-selects.
            # Null when unset. Server-side so swapping it is an env edit, not a
            # frontend release -- the client never hardcodes a model id.
            "pilot_model": free_pilot_model() or None,
        },
        # The editor shows the BESSER Lab chat only on a lab instance.
        "lab": {"enabled": settings.lab_enabled},
    }


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/preview
# ---------------------------------------------------------------------


@router.post("/spec-driven/preview", response_model=SmartPreviewResponse)
@handle_endpoint_errors("smart_preview")
async def smart_preview(
    request: SmartPreviewRequest, runtime: SpecDrivenRuntimeDep, settings: SettingsDep, principal: RunPrincipalDep,
) -> dict:
    """Return the plan spec-driven generate would run, without executing it.

    The response lets the UI show a confirmation screen before the user
    commits their API key and budget. Preview never calls an LLM — the
    classifier is pure heuristics plus the project's model presence —
    so no api_key is required and the response is instant.

    Returns (simplified)::

        {
          "primary_kind": "class",
          "auxiliary_kinds": ["gui", "agent"],
          "target_generator": "generate_web_app",
          "target_generator_confidence": 0.8,
          "summary": "Generate full-stack web app from Class Diagram; "
                     "also using GUI Model, Agent Model",
          "estimated_turns": 18,
          "estimated_cost_usd": 0.59,
          "estimated_duration_seconds": 195,
          "notes": [...],
          "model_summary": {"primary": "class", "present": [...]},
          "model_change": {"verdict": "large", "gone": 0.54, ...},  # modify only
          "base_available": true  # modify only; false: the run builds from scratch
        }

    Errors are mapped by ``handle_endpoint_errors`` (``ValueError`` -> 400).
    A modify's ``base_run_id`` must belong to the request's ``X-BESSER-Principal``.
    """
    if request.base_run_id:
        _require_run_access(runtime, settings, request.base_run_id, principal, "preview")
    # Off the event loop: a large project takes seconds, which would stall
    # every SSE stream, heartbeat and /cancel on this process. The default
    # pool, not the runtime's: this keyless call must not take run threads.
    assembled = await asyncio.to_thread(
        assemble_models_from_project,
        request.project, primary_kind_override=request.primary_kind_override,
    )
    plan = await asyncio.to_thread(
        build_preview,
        assembled,
        instructions=request.instructions,
        max_cost_usd=request.max_cost_usd,
        max_runtime_seconds=request.max_runtime_seconds,
        mode=request.mode,
    )
    payload = plan.to_dict()
    # An unknown override was ignored, as generate and resume ignore it: the plan says so.
    payload["notes"] = [*request.ignored_overrides, *payload["notes"]]
    payload["model_summary"] = assembled.summary()
    # For a modify: how the model relates to the base app's, so the UI can ask
    # "update the existing app / start fresh". None = unknown, keep modifying.
    model_change = base_available = None
    if request.mode == "modify" and request.base_run_id:
        base = await runtime.registry.get(request.base_run_id)
        base_dir, base_archive = modify_base(base)
        base_available = base_dir is not None or base_archive is not None
        change = None
        if base_dir is not None:
            change = await asyncio.to_thread(compare_with_base, base_dir, assembled.domain_model)
        elif base_archive is not None and base.packaged:  # an upload's run records are not read
            change = await asyncio.to_thread(
                lambda: compare_with_recipe(archived_recipe_text(base_archive), assembled.domain_model))
        model_change = change.to_dict() if change else None
    payload["model_change"] = model_change
    payload["base_available"] = base_available
    return payload


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/resume/{run_id}
# ---------------------------------------------------------------------


@router.post("/spec-driven/resume/{run_id}", response_class=StreamingResponse)
async def resume_smart_gen(
    run_id: str,
    request: SmartGenerateRequest,
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    http_request: Request,
    principal: RunPrincipalDep,
) -> StreamingResponse:
    """Resume a spec-driven generate run that crashed before completion.

    Takes the same ``SmartGenerateRequest`` shape as ``/spec-driven/generate``
    — the user re-supplies their API key and the current project, which
    we hash and compare against the checkpoint's fingerprint before
    accepting the resume. The orchestrator picks up from the last saved
    turn; earlier tool calls are not re-executed.

    Returns 404 when the run_id has no recoverable workspace (either
    never existed, was swept, or completed cleanly — in which case its
    checkpoint was intentionally deleted on success).

    A resume refused after the stream opened (changed project or
    instructions, unreadable checkpoint, rejected key) streams its error to
    this caller only: the stored run keeps its status, events and outcome.

    The run_id path pattern matches hex[32] to keep malformed IDs out
    of the filesystem scan performed by ``_locate_run_temp_dir``.
    """
    _refuse_on_lab(settings)
    # Resume takes the same request shape as /generate and spends the same
    # way — gate it identically or it becomes the way around the gate.
    _require_demo_token(request)

    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(status_code=422, detail="Invalid run_id format")
    # Rebuilt from its parsed value: the id reaches file names, and static
    # analysis does not read the pattern above as path validation.
    run_id = uuid.UUID(hex=run_id).hex
    _require_run_access(runtime, settings, run_id, principal, "resume")

    if runtime.durable_runs.stopping:
        raise _server_stopping_error()
    # The operator's kill switch, read at every resume, before anything is held.
    shell_switched_off = _refuse_switched_off_tier(request, settings)

    # Atomically reserve the checkpoint/run ID before the global slot.
    # This prevents the original run and a resume (or two resumes) from
    # sharing one workspace and checkpoint.
    cancel_event = await runtime.active_runs.reserve(run_id)
    if cancel_event is None and runtime.active_runs.is_cleaning_up(run_id):
        raise HTTPException(
            status_code=409,
            detail=(
                "The previous attempt of this run is still finishing its clean-up. "
                "Retry in a few seconds."
            ),
            headers={"Retry-After": str(_CLEAN_UP_RETRY_AFTER_SECONDS)},
        )
    if cancel_event is None:
        raise HTTPException(
            status_code=409,
            detail=(
                "This spec-driven generation run is already active or being resumed."
            ),
        )

    # Checked while holding the run id: nothing else writes the workspace now,
    # so the stream's own checks find the checkpoint this one found.
    if _locate_run_temp_dir(run_id) is None:
        await runtime.active_runs.release(run_id, cancel_event)
        raise HTTPException(
            status_code=404,
            detail=(
                "No recoverable workspace for this run_id. The crashed "
                "run's temp directory has either been swept or the run "
                "completed cleanly. Start a fresh run via /spec-driven/generate."
            ),
        )

    # Same concurrency gate as /spec-driven/generate - a resumed run consumes
    # the same resources as a fresh one.
    try:
        client = _acquire_client_slot(runtime, http_request)
    except HTTPException:
        await runtime.active_runs.release(run_id, cancel_event)
        raise
    if not runtime.slots.try_acquire():
        runtime.client_slots.release(client)
        await runtime.active_runs.release(run_id, cancel_event)
        raise HTTPException(
            status_code=429,
            detail=(
                "Too many spec-driven generation runs are in flight right now. "
                "Retry in a moment."
            ),
        )

    runner = SmartGenerationRunner(
        request,
        runtime=runtime,
        resume_run_id=run_id,
        reserved_cancel_event=cancel_event,
        shell_switched_off=shell_switched_off,
    )
    source = _stream_with_slot_release(
        runner.generate_and_stream(),
        runtime,
        run_reservation=(run_id, cancel_event),
        after_release=runner.release_disk,
        client=client,
    )
    # The stored run (status, frames, its ``done``) is replaced only once the
    # runner has accepted the checkpoint. Until then its frames are held here.
    held: list[bytes] = []
    try:
        async for frame in source:
            held.append(frame)
            if runner.resume_accepted:
                break
    except BaseException:
        cancel_event.set()
        await source.aclose()
        raise
    if not runner.resume_accepted:
        # Refused (checkpoint, project, key or request): the previous attempt
        # stays as it was, and only this caller is told why.
        logger.info("Run %s: resume refused; the stored run is unchanged", run_id)
        return _held_stream_response(held, run_id)

    async def _held_then_live() -> AsyncIterator[bytes]:
        try:
            for frame in held:
                yield frame
            async for frame in source:
                yield frame
        finally:
            await source.aclose()

    try:
        await runtime.durable_runs.start(
            run_id,
            _held_then_live(),
            resume=True,
            cancel=cancel_event.set,
            on_abandoned=(
                cancel_event.set if settings.llm_cancel_abandoned_runs else None
            ),
            resume_available=lambda: _locate_run_temp_dir(run_id) is not None,
            disconnect_grace_seconds=settings.llm_disconnected_grace_seconds,
        )
    except BaseException as exc:
        # Closing the runner stops its worker and frees the slot and run id.
        cancel_event.set()
        await source.aclose()
        if isinstance(exc, ServerStopping):  # the shutdown began after the check above
            raise _server_stopping_error() from None
        raise
    return _run_stream_response(runtime.durable_runs, run_id)


def _held_stream_response(frames: list[bytes], run_id: str) -> StreamingResponse:
    """Stream frames that were not stored (a refused resume) to this caller only."""
    async def _frames() -> AsyncIterator[bytes]:
        for frame in frames:
            yield frame

    return StreamingResponse(
        _frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-BESSER-Run-Id": run_id,
        },
    )


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/cancel/{run_id}
# ---------------------------------------------------------------------


@router.post("/spec-driven/cancel/{run_id}")
@handle_endpoint_errors("cancel_smart_gen")
async def cancel_smart_gen(
    runtime: SpecDrivenRuntimeDep,
    lab: OptionalLabServiceDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    lab_user: Optional[LabUser] = Depends(_lab_user_on_lab),
    run_id: str = Path(
        ...,
        pattern=r"^[a-f0-9]{32}$",
        description="Hex run ID returned in the `start` SSE event",
    ),
) -> dict:
    """Signal a live spec-driven generation run to stop at its next turn.

    Returns ``{"status": "cancelled"}`` if the run was found and
    signalled, ``{"status": "not_found"}`` if no live run exists for
    that ID (already finished, never existed, or download already
    happened).

    The user's BYOK budget stops accruing once the orchestrator hits
    the next turn boundary (typically within a few seconds). The SSE
    stream emits a final ``error(code="CANCELLED")`` event before
    closing so the frontend can show a definite "stopped by user"
    state instead of waiting for ``done``.

    On a BESSER Lab instance a lab run stops only for the login that started it, the change's owner or a lab
    admin; anyone else gets 403 and the run goes on.
    """
    if lab is not None and lab_user is not None:
        if await asyncio.to_thread(lab.can_stop, run_id, lab_user.login) is False:
            raise HTTPException(status_code=403, detail="Only the login that started this run, the change's "
                                                        "owner or a lab admin can stop it.")
    _require_run_access(runtime, settings, run_id, principal, "cancel")
    cancelled = await runtime.active_runs.request_cancellation(run_id)
    return {"status": "cancelled" if cancelled else "not_found", "runId": run_id}


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/finish/{run_id}
# ---------------------------------------------------------------------


@router.post("/spec-driven/finish/{run_id}", dependencies=_LAB_RUN_ACCESS)
@handle_endpoint_errors("finish_smart_gen")
async def finish_smart_gen(
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    run_id: str = Path(
        ...,
        pattern=r"^[a-f0-9]{32}$",
        description="Hex run ID returned in the `start` SSE event",
    ),
) -> dict:
    """Ask a live spec-driven run to stop working and run its final checks on what it has.

    At its next turn boundary the run's work phase hands off to validation, which checks and
    packages the result as usual; the run ends with a ``done`` event carrying
    ``finishedEarly: true``. Once validation has started the request changes nothing.

    Returns ``{"status": "finishing"}`` when a live run was found and asked,
    ``{"status": "not_found"}`` when none is live under that ID.
    """
    _require_run_access(runtime, settings, run_id, principal, "finish")
    asked = await runtime.active_runs.request_finish(run_id)
    return {"status": "finishing" if asked else "not_found", "runId": run_id}


# ---------------------------------------------------------------------
# GET /besser_api/spec-driven/download/{run_id}
# ---------------------------------------------------------------------


@router.get("/spec-driven/download/{run_id}", response_class=StreamingResponse, dependencies=_LAB_RUN_ACCESS)
@handle_endpoint_errors("download_smart")
async def download_smart(
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    run_id: str = Path(
        ...,
        pattern=r"^[a-f0-9]{32}$",
        description="Hex run ID returned in the `done` SSE event",
    ),
) -> StreamingResponse:
    """Download the output produced by a completed run.

    Re-downloadable until the TTL sweep expires the entry
    (``BESSER_LLM_ARCHIVE_TTL_SECONDS``, default 24 hours) — a transient network
    failure during the blob fetch must not permanently lose an artifact
    the user paid minutes and dollars to produce. Cleanup is owned
    entirely by ``SmartRunRegistry.periodic_sweep``; this endpoint no
    longer deletes anything.
    """
    _require_run_access(runtime, settings, run_id, principal, "download")
    entry = await runtime.registry.get(run_id)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown or expired run ID",
        )

    try:
        # Only a regular file in the run's download dir, never through a link.
        handle = open_plain(entry.file_path, "rb", root=run_download_dir(entry.temp_dir))
    except OSError:
        logger.error(
            "SmartRunRegistry had an entry for %s but file %s is missing or not a plain file",
            run_id,
            entry.file_path,
        )
        raise HTTPException(
            status_code=404,
            detail="Generated output is no longer available",
        )

    media_type = (
        "application/zip"
        if entry.is_zip
        else mimetypes.guess_type(entry.file_name)[0] or "application/octet-stream"
    )

    async def _iter_file() -> AsyncIterator[bytes]:
        with handle as fh:
            while True:
                chunk = fh.read(_DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                yield chunk

    safe_filename = _safe_attachment_filename(
        entry.file_name,
        fallback="besser_smart_output.zip" if entry.is_zip else "besser_smart_output.bin",
    )

    return StreamingResponse(
        _iter_file(),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_filename}"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/spec-driven/download/{run_id}/model", response_model=RunModelResponse, dependencies=_LAB_RUN_ACCESS)
@handle_endpoint_errors("download_smart_model")
async def download_smart_model(
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    run_id: str = Path(
        ...,
        pattern=r"^[a-f0-9]{32}$",
        description="Hex run ID of a `done` SSE event that carried `updatedModel`",
    ),
) -> dict:
    """The project model a modify run's model sync changed, for the editor to offer.

    The same export the GitHub push writes for the run, kept as long as its
    download. 404 when the run is unknown or expired, or changed no model.
    """
    _require_run_access(runtime, settings, run_id, principal, "download")
    entry = await runtime.registry.get(run_id)
    export = await asyncio.to_thread(run_updated_project_export, entry) if entry is not None else None
    if export is None:
        raise HTTPException(status_code=404, detail="This run changed no model, or it has expired")
    return {"run_id": run_id, "project_export": export}


# ---------------------------------------------------------------------
# POST /besser_api/run-principal
# ---------------------------------------------------------------------


@router.post("/run-principal", response_model=RunPrincipalResponse)
async def mint_run_principal(
    github_sessions: GitHubSessionsDep,
    settings: SettingsDep,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session"),
) -> RunPrincipalResponse:
    """Mint the principal a client sends as ``X-BESSER-Principal`` on its spec-driven requests.

    Signed in to GitHub (``X-GitHub-Session``): the GitHub user's principal,
    the same for every session of that user. Otherwise a new random one, which
    the client keeps. A run belongs to the principal that started or imported
    it. Outside ``/spec-driven/`` on purpose: the backend serves it, since it
    holds the GitHub sessions and the key; the worker only compares hashes.
    """
    session = github_sessions.user_tokens.get(github_session) if github_session else None
    user_id = session.get("user_id") if isinstance(session, dict) else None
    oauth_secret = settings.github_client_secret.get_secret_value()
    if isinstance(user_id, int) and oauth_secret:
        return RunPrincipalResponse(principal=run_access.github_principal(user_id, oauth_secret), kind="github")
    if session is not None:
        logger.info("Signed-in session given an anonymous principal: %s",
                    "GITHUB_CLIENT_SECRET is unset" if user_id is not None else "the session has no GitHub user id")
    return RunPrincipalResponse(principal=run_access.mint_anonymous_principal(), kind="anonymous")


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/push-to-github
# ---------------------------------------------------------------------


@router.post("/spec-driven/push-to-github", response_model=PushSmartToGitHubResponse, dependencies=_LAB_RUN_ACCESS)
async def push_spec_driven_to_github(
    github_sessions: GitHubSessionsDep,
    req: PushSmartToGitHubRequest,
    runtime: SpecDrivenRuntimeDep,
    settings: SettingsDep,
    principal: RunPrincipalDep,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session"),
) -> PushSmartToGitHubResponse:
    """Push a finished spec-driven generation run to a GitHub repository.

    Unlike ``/deploy-webapp`` (which regenerates deterministically and
    would discard the LLM's customizations), this pushes the *stored*
    artifact for ``run_id`` — the exact code the user saw and paid for —
    plus the re-importable model source under ``buml/``.

    Flow:
      1. Gate on the ``X-GitHub-Session`` header (same helper the other
         GitHub endpoints use — the real token never reaches the client).
      2. Resolve the stored run from the run registry (404 when it
         has been swept past its TTL — the user must re-generate).
      3. Copy the stored file tree into a fresh temp dir, skipping build/
         dependency dirs, ``.besser_*`` internals, and any ``.env`` that
         carries a real secret.
      4. Inject ``buml/`` model files + ``buml/diagrams.json``.
      5. Create (default private) or reuse the repo, resolve the branch.
      6. Commit what the run changed relative to the commit it started from:
         files the run never held (build output, ``*.db``, symlinks, secret
         files) stay as they are in the repo.

    The run must belong to the request's ``X-BESSER-Principal``; a run the
    push creates for merged commits (``base_run_id``) belongs to it too.
    """
    # ---- 1. GitHub auth gate ----
    if not github_session:
        raise HTTPException(
            status_code=401,
            detail="GitHub authentication required. Please sign in with GitHub first.",
        )
    access_token = get_user_token(github_sessions, github_session)
    if not access_token:
        raise HTTPException(
            status_code=401,
            detail="GitHub session expired. Please sign in again.",
        )

    _require_run_access(runtime, settings, req.run_id, principal, "push")

    # ---- 2. Resolve the stored run (non-destructive; None if swept) ----
    entry = await runtime.registry.get(req.run_id)
    if entry is None or not entry.temp_dir or not os.path.isdir(entry.temp_dir):
        # Machine-usable code the frontend can branch on, plus a human
        # hint: "This generation has expired — re-generate to push."
        raise HTTPException(status_code=404, detail="run_expired")

    deploy_config = req.deploy_config
    repo_name = _sanitize_repo_name(deploy_config.repo_name)

    try:
        pushed = await push_run_to_github(entry, req, access_token, repo_name, runtime.registry)
    except UpstreamError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "push_spec_driven_to_github") from exc
    except Exception:
        logger.exception("Unexpected error in push_spec_driven_to_github")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during GitHub push.",
        )
    if pushed.base_run_id:
        run_access.record_owner(pushed.base_run_id, principal)
    return pushed


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/import-generated-code
# ---------------------------------------------------------------------


@router.post("/spec-driven/import-generated-code", response_model=ImportGeneratedCodeResponse)
async def import_generated_code_run(
    github_sessions: GitHubSessionsDep,
    runtime: SpecDrivenRuntimeDep,
    principal: RunPrincipalDep,
    file: UploadFile = File(...),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session"),
) -> ImportGeneratedCodeResponse:
    """Store the output of a deterministic generator as a run, to push it to GitHub.

    ``/generate-output`` keeps nothing on the server, so its output (a ZIP or
    a single file, such as the SQL generator's ``.sql``) has no run for
    ``/spec-driven/push-to-github`` to push. The editor uploads the file it
    received; the returned ``run_id`` is then pushed like any other run.
    Only a session signed in to GitHub, the one thing the run is for, may
    store one. The run belongs to the request's ``X-BESSER-Principal``.
    """
    if not github_session:
        raise HTTPException(
            status_code=401,
            detail="GitHub authentication required. Please sign in with GitHub first.",
        )
    if not get_user_token(github_sessions, github_session):
        raise HTTPException(
            status_code=401,
            detail="GitHub session expired. Please sign in again.",
        )
    content = await file.read(MAX_GENERATED_CODE_BYTES + 1)
    if len(content) > MAX_GENERATED_CODE_BYTES:
        raise HTTPException(status_code=413, detail="The generated code is too large to save to GitHub.")
    if not content:
        raise HTTPException(status_code=400, detail="The generated file is empty.")
    # Storing writes up to the archive caps to disk, so it takes a run slot
    # (BESSER_LLM_MAX_CONCURRENT_RUNS), like an import from GitHub.
    if not runtime.slots.try_acquire():
        raise HTTPException(
            status_code=429,
            detail="Too many imports and generation runs are in flight right now. Retry in a moment.",
        )
    try:
        run_id = await import_generated_code(content, file.filename or "", runtime.registry)
    except ValueError as exc:
        # Unsafe paths, the archive caps, a damaged ZIP, an unusable file name.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Unexpected error in import_generated_code_run")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while storing the generated code.",
        )
    finally:
        runtime.slots.release()
    run_access.record_owner(run_id, principal)
    return ImportGeneratedCodeResponse(run_id=run_id)


# ---------------------------------------------------------------------
# POST /besser_api/spec-driven/import-github-run
# ---------------------------------------------------------------------


@router.post("/spec-driven/import-github-run", response_model=ImportGitHubRunResponse)
async def import_github_run(
    github_sessions: GitHubSessionsDep,
    req: ImportGitHubRunRequest,
    runtime: SpecDrivenRuntimeDep,
    principal: RunPrincipalDep,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session"),
) -> ImportGitHubRunResponse:
    """Import an existing BESSER-created GitHub repo as a modify seed.

    The counterpart to ``/spec-driven/push-to-github``: instead of *writing* a
    finished run to GitHub, this *reads* a repo we previously created (so
    it carries the generated code plus a re-importable ``buml/diagrams.json``)
    back into the editor so the user can continue from it.

    Flow:
      1. Gate on the ``X-GitHub-Session`` header (same helper the other
         GitHub endpoints use — the real token never reaches the client).
      2. Resolve the target branch (repo default when none is requested).
      3. Pin the branch head, then download + extract the repo at that
         commit into the shared run workspace.
      4. Register that code tree as a run in the run registry under a
         fresh ``run_id``. A later ``/spec-driven/generate`` with
         ``mode="modify"`` and ``base_run_id=run_id`` seeds its workspace from
         exactly this tree, in whichever container runs it. The run belongs
         to the request's ``X-BESSER-Principal``.
      5. Read ``buml/diagrams.json`` (the re-importable model) if present.

    Returns ``{ run_id, project, has_model, owner, repo, branch, commit_sha,
    message }``.
    ``project`` is the parsed ``diagrams.json`` (or ``null`` when the repo
    has no BESSER model — the frontend must then tell the user to open the
    repo in the editor first before it can be smart-modified).
    """
    # ---- 1. GitHub auth gate (identical to spec-driven push-to-github) ----
    if not github_session:
        raise HTTPException(
            status_code=401,
            detail="GitHub authentication required. Please sign in with GitHub first.",
        )
    access_token = get_user_token(github_sessions, github_session)
    if not access_token:
        raise HTTPException(
            status_code=401,
            detail="GitHub session expired. Please sign in again.",
        )

    # An import downloads and unpacks up to the archive caps and may call an
    # LLM, so it takes a run slot (BESSER_LLM_MAX_CONCURRENT_RUNS) like a run.
    if not runtime.slots.try_acquire():
        raise HTTPException(
            status_code=429,
            detail="Too many imports and generation runs are in flight right now. Retry in a moment.",
        )
    try:
        imported = await import_run_from_github(req, access_token, runtime.registry)
    except UpstreamError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "import_github_run", repo_missing_on_404=True) from exc
    except ValueError as exc:
        # download_repo_tarball's size / member-count / unsafe-path refusals.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Unexpected error in import_github_run")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during GitHub import.",
        )
    finally:
        runtime.slots.release()
    run_access.record_owner(imported.run_id, principal)
    return imported
