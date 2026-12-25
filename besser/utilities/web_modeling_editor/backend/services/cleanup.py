"""
Temporary file cleanup service for the BESSER backend.

Scans the system temp directory for BESSER-created temporary directories
and removes those older than a configurable threshold. A periodic background
task ensures cleanup runs automatically while the application is running.
"""

import asyncio
import logging
import os
import shutil
import tempfile
import time

from besser.utilities.web_modeling_editor.backend.constants.constants import (
    LLM_TEMP_DIR_PREFIX,
    TEMP_DIR_PREFIXES,
)
from besser.utilities.web_modeling_editor.backend.settings import TEMP_DIR_MAX_AGE_HOURS, get_settings

logger = logging.getLogger(__name__)

# Prefixes older releases used before every temp dir carried a ``besser_``
# prefix. Still matched so directories left behind by those releases are
# removed too.
_LEGACY_TEMP_PREFIXES = (
    "user_profile_",
)

# All known prefixes used by BESSER when creating temp directories. Add new
# prefixes to ``TEMP_DIR_PREFIXES`` in constants.py, not here.
_BESSER_TEMP_PREFIXES = TEMP_DIR_PREFIXES + _LEGACY_TEMP_PREFIXES

# How often the background cleanup task runs (in seconds).
_CLEANUP_INTERVAL_SECONDS = 3600  # 1 hour




def _finished_run_max_age(root: str, name: str) -> int:
    """Seconds the folder ``name`` of a spec-driven run is kept for its owner; 0 unless the run finished.

    A finished run has a manifest in ``<workspace>.download``. A failed or
    interrupted one has none, and only the temp cleanup removes its workspace.
    """
    # Imported here: the spec_driven package imports this module.
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        _DOWNLOAD_MANIFEST_NAME,
        run_download_dir,
    )

    download_dir = run_download_dir(name.partition(".")[0])
    if not os.path.isfile(os.path.join(root, download_dir, _DOWNLOAD_MANIFEST_NAME)):
        return 0
    settings = get_settings()
    return settings.llm_archive_ttl_seconds if name == download_dir else settings.llm_download_ttl_seconds


def cleanup_old_temp_files(max_age_hours: int = TEMP_DIR_MAX_AGE_HOURS) -> None:
    """Remove BESSER-created temp directories older than *max_age_hours*.

    The function iterates over the system temp directory, identifies
    directories whose names start with one of the known BESSER prefixes,
    and deletes any that were last modified more than *max_age_hours* ago.
    The folders of a finished spec-driven run are kept for the run's
    configured lifetimes when those are longer (:func:`_finished_run_max_age`).

    Errors on individual directories are logged and silently skipped so
    that one problematic entry does not prevent the rest from being cleaned.
    Run records past their retention go too (``prune_run_evidence``).
    """
    now = time.time()
    max_age = max_age_hours * 3600
    removed = 0

    scan_roots: list[tuple[str, tuple[str, ...]]] = [
        (tempfile.gettempdir(), _BESSER_TEMP_PREFIXES)
    ]
    workspace_root = get_settings().llm_run_workspace_root
    if workspace_root:
        configured = os.path.abspath(os.path.expanduser(workspace_root))
        if os.path.normcase(configured) != os.path.normcase(tempfile.gettempdir()):
            # The persistent volume is dedicated to spec-driven runs;
            # never apply the broader temp prefix set to that location.
            scan_roots.append((configured, (LLM_TEMP_DIR_PREFIX,)))

    for tmp_root, prefixes in scan_roots:
        try:
            entries = os.listdir(tmp_root)
        except OSError:
            logger.warning("Unable to list temp directory %s", tmp_root)
            continue

        for entry in entries:
            if not any(entry.startswith(prefix) for prefix in prefixes):
                continue

            full_path = os.path.join(tmp_root, entry)
            if not os.path.isdir(full_path):
                continue

            try:
                age = now - os.path.getmtime(full_path)
                if age > max_age and (not entry.startswith(LLM_TEMP_DIR_PREFIX)
                                      or age > _finished_run_max_age(tmp_root, entry)):
                    shutil.rmtree(full_path, ignore_errors=True)
                    removed += 1
            except OSError as exc:
                logger.debug("Skipping temp entry %s: %s", full_path, exc)

    if removed:
        logger.info("Cleaned up %d stale BESSER temp directories", removed)
    # Imported here: the spec_driven package imports this module.
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_evidence import prune_run_evidence
    prune_run_evidence()


async def _periodic_cleanup(max_age_hours: int = TEMP_DIR_MAX_AGE_HOURS) -> None:
    """Run :func:`cleanup_old_temp_files` in a thread every hour, off the event loop."""
    while True:
        await asyncio.sleep(_CLEANUP_INTERVAL_SECONDS)
        try:
            await asyncio.to_thread(cleanup_old_temp_files, max_age_hours=max_age_hours)
        except Exception:
            logger.exception("Error during periodic temp-file cleanup")


def schedule_cleanup(max_age_hours: int = TEMP_DIR_MAX_AGE_HOURS) -> asyncio.Task:
    """Start the periodic cleanup background task.

    Should be called once during application startup (inside the lifespan
    context manager). Returns the :class:`asyncio.Task` so that the caller
    can cancel it on shutdown if desired.
    """
    task = asyncio.create_task(_periodic_cleanup(max_age_hours=max_age_hours))
    # Prevent the task from being garbage-collected while it is running.
    task.add_done_callback(lambda t: t.result() if not t.cancelled() else None)
    logger.info(
        "Scheduled periodic temp-file cleanup (max_age_hours=%d, interval=%ds)",
        max_age_hours,
        _CLEANUP_INTERVAL_SECONDS,
    )
    return task
