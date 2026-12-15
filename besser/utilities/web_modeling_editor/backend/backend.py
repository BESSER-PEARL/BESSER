"""
BESSER Backend API

This module provides FastAPI endpoints for the BESSER web modeling editor backend.
It handles code generation from UML diagrams using various generators.

The editor is available at: https://editor.besser-pearl.org
"""

# Standard library imports
import asyncio
import logging
import os
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response as StarletteResponse

from besser.llm.catalog import load_model_catalog
from besser.spec_driven_agent.execution.sandbox import sandbox_selftest_error, sandbox_supported_platform
from besser.spec_driven_agent.settings import AgentSettings
from besser.utilities.provenance import get_besser_version, get_build_sha
from besser.utilities.web_modeling_editor.backend.middleware import setup_middleware

# Backend constants (no circular dependency risk)
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    MAX_REQUEST_SIZE,
    API_VERSION,
    APP_HOST_KEY_HEADER,
    DEFAULT_CORS_ORIGINS,
    EXPORT_WARNING_HEADER,
)

# Pre-load services.converters before config to avoid circular import:
# config -> baf_generator -> services.converters -> services/__init__ -> deployment -> config
import besser.utilities.web_modeling_editor.backend.services.converters  # noqa: F401

# Backend configuration (safe now that converters are loaded)
from besser.utilities.web_modeling_editor.backend.config import (
    SUPPORTED_GENERATORS,
)

# Backend response models
from besser.utilities.web_modeling_editor.backend.models.responses import (
    ApiInfoResponse,
)

# Backend exceptions
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
    ValidationError,
    GenerationError,
)

# Temporary file cleanup
from besser.utilities.web_modeling_editor.backend.services.cleanup import (
    cleanup_old_temp_files,
    schedule_cleanup,
)

# Application routers
from besser.utilities.web_modeling_editor.backend.routers import (
    github_oauth,
    github_deploy_api,
    generation_router,
    conversion_router,
    kg_router,
    validation_router,
    deployment_router,
    spec_driven_router,
    telemetry_router,
    agent_simulator_router,
    app_host_router,
    traceability_router,
    lab_router,
)

# Per-app state, built in the lifespan (see dependencies.py)
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import AgentSimulatorState
from besser.utilities.web_modeling_editor.backend.services.deployment.app_host import deploy_rate_limiter
from besser.utilities.web_modeling_editor.backend.services.deployment.session_store import GitHubSessions
from besser.utilities.web_modeling_editor.backend.services.kg.validation import consistency_check_slots
from besser.utilities.web_modeling_editor.backend.services.lab.service import (
    LabUnavailableError,
    create_lab_service,
    enable_lab_log,
    run_preview_llm_proxy,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import sdmx_import_slots
from besser.utilities.web_modeling_editor.backend.services.validators.alloy.semantic_consistency import (
    semantic_check_slots,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    SpecDrivenRuntime,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_access
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_record import enable_run_log
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings, get_settings

logger = logging.getLogger(__name__)



class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to all responses."""

    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data: blob:; "
            "connect-src 'self' https://api.github.com https://github.com; "
            "frame-ancestors 'none'"
        )
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        return response


class RequestSizeLimitMiddleware:
    """Reject requests that exceed MAX_REQUEST_SIZE.

    Pure ASGI on purpose, and not ``BaseHTTPMiddleware``. The previous
    version read the body to enforce the cap, which consumes the receive
    channel, and then every attempt to put it back was wrong on one
    Starlette or the other:

    * consuming and NOT replaying deadlocks every POST on 0.27.0 - the
      endpoint waits forever for a body that is already gone;
    * replaying a constant ``http.request`` fixes 0.27.0 and breaks 0.36.3,
      where ``BaseHTTPMiddleware`` polls receive again to await the client
      disconnect, sees a second ``http.request`` and raises "Unexpected
      message received" - a 500 on every POST;
    * replaying then returning ``http.disconnect`` still breaks 0.36.3,
      because that version already caches and replays the body itself, so
      any manual ``_receive`` collides with its own machinery.

    `fastapi` is unpinned in this package's requirements, so a fresh build
    takes whichever Starlette pip resolves. The size check therefore must
    not depend on that at all - so it never reads the body. It inspects
    ``content-length`` and otherwise counts bytes as they stream past,
    leaving the body untouched for the application to read normally.
    """

    def __init__(self, app, max_size: Optional[int] = None):
        self.app = app
        self.max_size = MAX_REQUEST_SIZE if max_size is None else max_size

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared:
            try:
                if int(declared) > self.max_size:
                    return await StarletteResponse(
                        "Request too large", status_code=413)(scope, receive, send)
            except ValueError:
                pass  # malformed header; the byte counter below still applies

        seen = 0

        async def counting_receive():
            """Count what actually arrives, without holding on to it.

            Covers an absent or understated ``content-length``. Once the cap
            is passed the body is cut off with a disconnect rather than
            streamed on: we are already past the point where a clean 413 can
            be sent, and continuing would defeat the limit entirely.
            """
            nonlocal seen
            message = await receive()
            if message.get("type") == "http.request":
                seen += len(message.get("body", b"") or b"")
                if seen > self.max_size:
                    logger.warning(
                        "Request body exceeded %d bytes with content-length %r; "
                        "cutting the stream", self.max_size, declared)
                    return {"type": "http.disconnect"}
            return message

        return await self.app(scope, counting_receive, send)


# ---------------------------------------------------------------------------
# Startup: environment variable validation
# ---------------------------------------------------------------------------

def _validate_env_vars() -> None:
    """Log a warning for each optional environment variable that is not set.

    None of them is needed to draw models and run generators, so the
    application is **not** terminated: services which do not depend on the
    missing variables keep working (graceful degradation).
    """
    settings = BackendSettings()
    optional = {
        # GitHub sign-in, push and deploy; drawing and generation work without them
        "GITHUB_CLIENT_ID": settings.github_client_id,
        "GITHUB_CLIENT_SECRET": settings.github_client_secret.get_secret_value(),
        "SMTP_PASSWORD": settings.smtp_password.get_secret_value(),
        # Not a backend setting: the code that uses it reads it.
        "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY"),
        # Live agent simulation returns 503 without it
        "AGENT_SIMULATOR_API_TOKEN": settings.agent_simulator_api_token.get_secret_value(),
    }
    for var, value in optional.items():
        if not value:
            logger.warning(
                "Optional environment variable %s is not set. "
                "Related functionality will be unavailable.", var,
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _validate_env_vars()
    enable_run_log()
    # A broken BESSER_MODEL_CATALOG stops startup here rather than silently
    # dropping a provider from the key dialog.
    load_model_catalog()
    from besser.generators.gui.tts import log_text2speech_environment
    log_text2speech_environment(logger)

    # Run an immediate cleanup of stale temp files left from previous runs,
    # then schedule a background task that repeats every hour. In a thread:
    # walking and deleting on a slow disk must not hold the event loop.
    await asyncio.to_thread(cleanup_old_temp_files)
    cleanup_task = schedule_cleanup()

    # Routes reach this state through the dependencies in dependencies.py.
    app.state.github_sessions = GitHubSessions.create(get_settings())
    app.state.agent_simulator = AgentSimulatorState.create(get_settings())
    app.state.kg_consistency_slots = consistency_check_slots()
    app.state.sdmx_import_slots = sdmx_import_slots()
    app.state.app_host_deploys = deploy_rate_limiter()
    app.state.semantic_check_slots = semantic_check_slots()
    runtime = SpecDrivenRuntime.create(get_settings())
    app.state.spec_driven = runtime
    # A deploy's SIGTERM refuses new runs and ends the live ones at once (cause ``shutdown``).
    restore_sigterm = runtime.stop_runs_on_sigterm()
    logger.info("Spec-driven runtime started (%d run slots)", get_settings().llm_max_concurrent_runs)
    # BESSER Lab, only on a lab instance: None when off or when it cannot start (``lab_unavailable`` says why).
    app.state.lab = None
    app.state.lab_unavailable = ""
    lab_tasks: list[asyncio.Task] = []
    if get_settings().lab_enabled:
        enable_lab_log()
        try:
            app.state.lab = await asyncio.to_thread(create_lab_service, get_settings())
        except LabUnavailableError as exc:
            app.state.lab_unavailable = str(exc)
    if app.state.lab is not None:
        lab_tasks.append(asyncio.create_task(app.state.lab.refresh_loop(), name="lab-base-refresh"))
        if app.state.lab.preview is not None:
            lab_tasks.append(asyncio.create_task(run_preview_llm_proxy(get_settings(), app.state.lab.preview),
                                                 name="lab-preview-llm-proxy"))

    # Download metadata lives beside artifacts on the persistent run volume,
    # so a backend/container restart does not invalidate a completed result.
    await runtime.registry.restore_persisted()

    # Sweep expired spec-driven generation download entries every minute.
    smart_gen_sweeper = asyncio.create_task(
        runtime.registry.periodic_sweep(),
        name="spec-driven-registry-sweeper",
    )
    durable_run_sweeper = asyncio.create_task(
        runtime.durable_runs.periodic_sweep(get_settings().llm_download_ttl_seconds),
        name="spec-driven-durable-run-sweeper",
    )
    # A run's owner record (its principal's hash) goes with its download (decision D10).
    run_owner_sweeper = asyncio.create_task(
        run_access.periodic_sweep(get_settings().llm_archive_ttl_seconds),
        name="spec-driven-run-owner-sweeper",
    )

    yield

    # Any other stop (SIGINT, an embedding server) ends the live runs here, before the loop drops them.
    await runtime.durable_runs.shut_down()
    restore_sigterm()
    # Cancel background tasks on shutdown.
    cleanup_task.cancel()
    smart_gen_sweeper.cancel()
    durable_run_sweeper.cancel()
    run_owner_sweeper.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass
    try:
        await smart_gen_sweeper
    except asyncio.CancelledError:
        pass
    try:
        await durable_run_sweeper
    except asyncio.CancelledError:
        pass
    try:
        await run_owner_sweeper
    except asyncio.CancelledError:
        pass
    for task in lab_tasks:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:  # a task that died earlier must not stop the lab's shutdown below
            logger.exception("BESSER Lab task %s had failed", task.get_name())
    if app.state.lab is not None:
        await asyncio.to_thread(app.state.lab.shutdown)
    runtime.close()
    logger.info("Spec-driven runtime stopped")



# Initialize FastAPI application
app = FastAPI(
    title="BESSER Backend API",
    description="Backend services for web modeling editor",
    version=API_VERSION,
    lifespan=lifespan,
)

# Security middlewares (applied before CORS so headers are set on all responses)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestSizeLimitMiddleware)

# Configure CORS middleware
_cors_env = get_settings().cors_origins
ALLOWED_ORIGINS = [origin.strip() for origin in _cors_env.split(",") if origin.strip()] if _cors_env else DEFAULT_CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    # Idempotency-Key lets the spec-driven client safely retry a run start
    # that failed at the transport layer (see spec_driven_router); the run
    # principal says whose run a spec-driven request is about (run_access).
    allow_headers=["Content-Type", "X-GitHub-Session", "Content-Disposition",
                   "Authorization", "Idempotency-Key", run_access.PRINCIPAL_HEADER,
                   APP_HOST_KEY_HEADER],
    expose_headers=["Content-Disposition", "X-BESSER-Run-Id", EXPORT_WARNING_HEADER],
)

# Request logging middleware (outermost – added last so it wraps everything)
setup_middleware(app)


# Include GitHub OAuth and deployment routers
app.include_router(github_oauth.router, prefix="/besser_api")
app.include_router(github_deploy_api.router, prefix="/besser_api")

# Include application routers
app.include_router(generation_router.router)
app.include_router(conversion_router.router)
app.include_router(kg_router.router)
app.include_router(kg_router.legacy_router)
app.include_router(validation_router.router)
app.include_router(deployment_router.router)
app.include_router(spec_driven_router.router)
app.include_router(telemetry_router.router)
app.include_router(agent_simulator_router.router)
app.include_router(app_host_router.router)
app.include_router(traceability_router.router)
# Always mounted, so the OpenAPI schema is one whatever BESSER_LAB_ENABLED says; with the lab off every
# lab route answers 404 from ``LabUserDep`` (a body that is not JSON at all gets FastAPI's 422 first).
app.include_router(lab_router.router)


# Exception handlers
# Pydantic's ``input`` (the whole body when a model validator fails, API keys
# included) and ``ctx`` are dropped from a 422; ``type`` / ``loc`` / ``msg`` stay.
_REDACTED_VALIDATION_ERROR_KEYS = frozenset({"input", "ctx"})


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(request, exc):
    errors = [
        {key: value for key, value in error.items() if key not in _REDACTED_VALIDATION_ERROR_KEYS}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


@app.exception_handler(ConversionError)
async def conversion_error_handler(request, exc):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(ValidationError)
async def validation_error_handler(request, exc):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(GenerationError)
async def generation_error_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


def _sandbox_is_mandatory() -> bool:
    """Same decision as ``sandboxed_command()``: elsewhere shell commands run unconfined by design."""
    policy = (AgentSettings().llm_shell_sandbox or "auto").strip().lower()
    return sandbox_supported_platform() and policy != "off"


def _unavailable_reason() -> Optional[str]:
    """Why this process cannot serve its work, or ``None``; for the log, never the response."""
    if get_settings().llm_enable_shell_tools and _sandbox_is_mandatory():
        sandbox_error = sandbox_selftest_error()
        if sandbox_error:
            return f"shell tools are enabled but the sandbox cannot start: {sandbox_error}"
    runtime = getattr(app.state, "spec_driven", None)
    if runtime is None or not runtime.durable_runs.store.writable():
        return "the spec-driven run store cannot be written"
    return None


# Health check endpoint. The public body is the status alone; the reason is logged.
# (The docstring is the OpenAPI description, pinned by .github/scripts/check_openapi.py.)
@app.get("/health")
async def health_check():
    """Simple health check for load balancers and monitoring."""
    logger.debug("Health check requested")
    reason = await asyncio.to_thread(_unavailable_reason)
    if reason:
        logger.warning("Health check: unavailable, %s", reason)
        return JSONResponse(status_code=503, content={"status": "unavailable"})
    return {"status": "ok"}


# API Root Endpoint
@app.get("/besser_api/", response_model=ApiInfoResponse)
def get_api_root():
    """
    Get API root information.

    Returns:
        dict: Basic API information including available generators
    """
    return {
        "message": "BESSER Backend API",
        "version": API_VERSION,
        "besser_version": get_besser_version(),
        "besser_build": get_build_sha(),
        "supported_generators": list(SUPPORTED_GENERATORS.keys()),
        "endpoints": {
            "generate": "/besser_api/generate-output",
            "generate_from_project": "/besser_api/generate-output-from-project",
            "smart_generate": "/besser_api/spec-driven/generate",
            "download_smart": "/besser_api/spec-driven/download/{run_id}",
            "deploy": "/besser_api/deploy-app",
            "export_buml": "/besser_api/export-buml",
            "export_project": "/besser_api/export-project-as-buml",
            "get_project_json_model": "/besser_api/get-project-json-model",
            "get_json_model": "/besser_api/get-json-model",
            "validate_diagram": "/besser_api/validate-diagram",
            "csv_to_domain_model": "/besser_api/csv-to-domain-model",
            "get_json_model_from_image": "/besser_api/get-json-model-from-image",
            "get_json_model_from_kg": "/besser_api/get-json-model-from-kg (deprecated, use kg/import-owl + kg/to-class-diagram)",
            "knowledge_graph": "/besser_api/kg/...",
            "transform_agent_model": "/besser_api/transform-agent-model-json",
            "recommend_agent_config_llm": "/besser_api/recommend-agent-config-llm",
            "get_agent_config_manual_mapping": "/besser_api/agent-config-manual-mapping",
            "recommend_agent_config_mapping": "/besser_api/recommend-agent-config-mapping",
            "feedback": "/besser_api/feedback",
            "check_ocl": "/besser_api/check-ocl (deprecated, use validate-diagram)"
        }
    }


def run(host: str = "0.0.0.0", port: int = 9000, log_level: str = "info") -> None:
    """Serve ``app`` with uvicorn until interrupted."""
    import uvicorn
    # Single process on purpose: the agent simulator router keeps its rate
    # limiter, per-actor session cap and session-ownership map in memory.
    # Adding workers would give each worker its own copy of that state.
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=log_level,
    )


def main(argv: Optional[list] = None) -> None:
    """Parse ``--host`` / ``--port`` / ``--log-level`` and run the server.

    The ``besser-wme-backend`` console script goes through
    :func:`besser.utilities.web_modeling_editor.backend.cli.main`, which adds
    a readable message when the backend dependencies are not installed.
    """
    from besser.utilities.web_modeling_editor.backend.cli import build_parser

    args = build_parser().parse_args(argv)
    run(host=args.host, port=args.port, log_level=args.log_level)


# Main application entry point
if __name__ == "__main__":
    main()
#The editor is available at: https://editor.besser-pearl.org
