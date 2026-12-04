"""Process state of the spec-driven runs: one ``SpecDrivenRuntime`` per app.

The backend's lifespan builds it and stores it on ``app.state.spec_driven``;
routes receive it through ``dependencies.get_spec_driven_runtime`` and pass it
to each :class:`~.runner.SmartGenerationRunner`. Nothing here is a module
global, so two apps in one process (or two tests) never share runs, slots or
threads.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
    DurableRunManager,
    SqliteRunEventStore,
    default_store_path,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartRunRegistry,
    _locate_run_temp_dir,
)
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings, get_settings

logger = logging.getLogger(__name__)

#: What the kill-switch file can switch off: the keyless tiers (a request's ``provider``) and the shell.
SWITCHABLE_TIERS = frozenset({"free", "sponsored", "shell"})
#: The kill-switch file's name next to the run store, when ``BESSER_LLM_TIER_SWITCH_FILE`` is unset.
TIER_SWITCH_FILE_NAME = "besser_tiers_off"
# A list of three names fits in far less; a bigger file is not one an operator wrote.
_TIER_SWITCH_MAX_BYTES = 4096


def tier_switch_path(settings: BackendSettings) -> str:
    """``BESSER_LLM_TIER_SWITCH_FILE``, or ``besser_tiers_off`` in the run store's directory."""
    return settings.llm_tier_switch_file or os.path.join(
        os.path.dirname(default_store_path(settings)), TIER_SWITCH_FILE_NAME)


def switched_off_tiers(settings: BackendSettings) -> frozenset[str]:
    """The tiers the kill-switch file switches off, read now (never cached).

    No file: none. The file lists tier names separated by whitespace or commas.
    A file that cannot be read or holds anything else switches every tier off
    (fail closed); the error log names the path, never the content.
    """
    path = tier_switch_path(settings)
    try:
        with open(path, "rb") as handle:
            raw = handle.read(_TIER_SWITCH_MAX_BYTES + 1)
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        logger.error("Tier switch file %s is unreadable (%s); every tier is switched off",
                     path, type(exc).__name__)
        return SWITCHABLE_TIERS
    try:
        names = frozenset(re.split(r"[\s,]+", raw.decode("utf-8").strip())) - {""}
    except UnicodeDecodeError:
        names = frozenset({"?"})
    if len(raw) > _TIER_SWITCH_MAX_BYTES or not names <= SWITCHABLE_TIERS:
        logger.error("Tier switch file %s is malformed (allowed names: %s); every tier is switched off",
                     path, ", ".join(sorted(SWITCHABLE_TIERS)))
        return SWITCHABLE_TIERS
    if names:
        logger.info("Tier switch file switches off: %s", ", ".join(sorted(names)))
    return names


class RunSlots:
    """The cap on spec-driven runs and GitHub imports in flight.

    Callers take a slot without waiting and answer HTTP 429 when none is left:
    a queued SSE connection would just look hung in the browser.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._held = 0

    def try_acquire(self) -> bool:
        """Take a slot if one is free; the caller must ``release`` it later."""
        # Called on the event loop thread only, with no await in between.
        if self._held >= self._limit:
            return False
        self._held += 1
        return True

    def release(self) -> None:
        """Return a slot; a release with none held is logged and ignored."""
        if self._held <= 0:
            logger.warning("RunSlots.release called with no slot held; ignored")
            return
        self._held -= 1


class ActiveRuns:
    """``run_id`` -> cancel event of each live run.

    The runner's orchestrator polls the event between turns; closing the SSE
    stream alone would not stop a run that is spending the user's key.
    """

    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}
        # Runs whose stream has ended but whose clean-up still holds the id.
        self._cleaning_up: set[str] = set()
        # ``run_id`` -> "finish now" event: the run stops working and goes to its final checks.
        self._finish: dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()

    async def reserve(self, run_id: str) -> Optional[asyncio.Event]:
        """Reserve ``run_id`` for one live runner; None when it is already taken."""
        event = asyncio.Event()
        async with self._lock:
            if run_id in self._events:
                return None
            self._events[run_id] = event
            self._finish[run_id] = asyncio.Event()
        return event

    async def release(self, run_id: str, event: asyncio.Event) -> bool:
        """Release ``run_id`` only when ``event`` still owns it."""
        async with self._lock:
            if self._events.get(run_id) is not event:
                return False
            self._events.pop(run_id, None)
            self._cleaning_up.discard(run_id)
            self._finish.pop(run_id, None)
            return True

    def mark_cleaning_up(self, run_id: str, event: asyncio.Event) -> None:
        """The run's stream has ended: it is no longer live, but keeps its id until ``release``."""
        # Event loop thread only, no await: atomic with respect to the methods above.
        if self._events.get(run_id) is event:
            self._cleaning_up.add(run_id)

    def is_cleaning_up(self, run_id: str) -> bool:
        """True while a finished run's clean-up still holds ``run_id``."""
        return run_id in self._cleaning_up

    async def request_cancellation(self, run_id: str) -> bool:
        """Signal a live run to stop at its next turn; False when no such run is live."""
        async with self._lock:
            event = None if run_id in self._cleaning_up else self._events.get(run_id)
        if event is None:
            return False
        event.set()
        return True

    def finish_event(self, run_id: str) -> Optional[asyncio.Event]:
        """The "finish now" event of a reserved run, or None."""
        return self._finish.get(run_id)

    async def request_finish(self, run_id: str) -> bool:
        """Ask a live run to finish now; False when no such run is live."""
        async with self._lock:
            event = None if run_id in self._cleaning_up else self._finish.get(run_id)
        if event is None:
            return False
        event.set()
        return True


@dataclass
class SpecDrivenRuntime:
    """Everything the spec-driven routes and runs share within one app."""

    registry: SmartRunRegistry
    durable_runs: DurableRunManager
    slots: RunSlots
    active_runs: ActiveRuns
    # Long runs stay off asyncio's default pool (``min(32, cpu + 4)`` threads),
    # which the quick ``to_thread`` endpoints (conversion, exports) also use.
    executor: ThreadPoolExecutor
    #: ``Idempotency-Key`` -> ``(run_id, request fingerprint, created_at)`` of recent run starts.
    idempotent_runs: dict[str, tuple[str, str, float]] = field(default_factory=dict)
    idempotency_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    #: Keys the request fingerprints, so the map holds no plain hash of a credential.
    idempotency_secret: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    #: Starts whose key was not recorded because every slot held a key inside its TTL.
    idempotency_keys_not_recorded: int = 0
    #: The map was full at the last start: the warning is logged once per full spell.
    idempotency_map_full: bool = False
    #: Work detached from any run (``spawn``), kept referenced until it ends.
    background: set = field(default_factory=set)

    @classmethod
    def create(
        cls,
        settings: Optional[BackendSettings] = None,
        *,
        store: Optional[SqliteRunEventStore] = None,
    ) -> "SpecDrivenRuntime":
        """Build the runtime; ``store`` defaults to the SQLite run store ``settings`` names."""
        settings = settings or get_settings()
        cap = settings.llm_max_concurrent_runs
        return cls(
            registry=SmartRunRegistry(),
            durable_runs=DurableRunManager(store or SqliteRunEventStore(
                default_store_path(settings),
                has_checkpoint=lambda run_id: _locate_run_temp_dir(run_id) is not None,
            )),
            slots=RunSlots(cap),
            active_runs=ActiveRuns(),
            # A little above the cap, so every admitted run gets its own thread.
            executor=ThreadPoolExecutor(max_workers=cap + 4, thread_name_prefix="smartgen"),
        )

    async def run_blocking(self, func, /, *args, **kwargs):
        """``asyncio.to_thread`` on this runtime's own pool."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, functools.partial(func, *args, **kwargs))

    def spawn(self, coroutine) -> asyncio.Task:
        """Run ``coroutine`` on its own; it handles its own errors."""
        task = asyncio.get_running_loop().create_task(coroutine)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task

    def close(self) -> None:
        """Stop taking new work; threads still running finish at interpreter exit."""
        self.executor.shutdown(wait=False)
