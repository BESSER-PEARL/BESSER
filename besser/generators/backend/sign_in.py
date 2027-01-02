"""Generating over an app that asks people to sign in: it goes on doing so until somebody turns that off.

The option ``accounts`` of :class:`~besser.generators.backend.BackendGenerator` and
:class:`~besser.generators.web_app.WebAppGenerator` is settled here, and what the run made of the sign-in is said here.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Callable, NamedTuple

from besser.generators import regeneration
from besser.generators.backend.api_generator import (
    ACCOUNTS_FILE, ACCOUNTS_TABLES, PROVIDER_LABELS, PROVIDER_VARIABLES, PROVIDERS_FILE,
)

logger = logging.getLogger(__name__)

OPEN_TO_ALL = "everybody who reaches the app can read and change its data"
TURN_OFF = f"accounts=false turns sign-in off, and then {OPEN_TO_ALL}"

# What closes the API, in main_api.py as it is generated. ``accounts.py`` alone closes nothing: it can be left over.
INSTALLED = re.compile(r"^[ \t]*(?:accounts\.install\(|from accounts import .*\binstall\b)", re.MULTILINE)
# Where the backend is in the output of a generator, by its id; for a web app also where one was before it had pages.
_BACKENDS = {"backend": ("",), "web_app": ("backend/", "")}


def providers_in(source: str) -> list[str]:
    """The providers people can sign in with, by the text of the backend's ``sign_in_providers.py``."""
    return [name for name, variables in PROVIDER_VARIABLES.items() if variables[0] in source]


class _App(NamedTuple):
    """What the files of a backend say of its sign-in."""

    #: Whether it asks people to sign in; None when a merge conflict in main_api.py leaves that open.
    closed: bool | None
    providers: list[str]


def _read_app(read: Callable[[str], str | None], inside: str) -> _App | None:
    """The backend in the folder ``inside`` of the output that ``read`` reads; None without a main_api.py."""
    main = read(inside + "main_api.py")
    if main is None:
        return None
    installed = {bool(INSTALLED.search(side)) for side in regeneration.sides_of(main)}
    if installed == {False}:
        return _App(False, [])
    accounts = read(inside + ACCOUNTS_FILE)
    if accounts is not None and ACCOUNTS_TABLES[0] not in accounts:  # a module of the user's own
        return _App(False, [])
    with_providers = PROVIDERS_FILE.removesuffix(".py") in (accounts or "")
    return _App(None if len(installed) > 1 else True,
                providers_in(read(inside + PROVIDERS_FILE) or "") if with_providers else [])


class SignIn:
    """Whether the app that is generated into a folder asks people to sign in, and what that makes of the app there.

    Args:
        accounts: The option; None when it was left out: the app that is there then decides.
        folder: The output folder.
        generator: The id of the generator.
        login_component: Whether a page of the model has a login component, which turns sign-in on.
    """

    def __init__(self, accounts: bool | None, folder: str, generator: str, login_component: bool = False):
        self.folder = folder
        self._left_out = accounts is None and not login_component
        self._why = "a page has a login component" if login_component else "accounts=true"
        self._inside = _BACKENDS[generator][0]
        before = was = None
        for inside in _BACKENDS[generator]:
            on_disk = _read_app(lambda rel: regeneration.text_on_disk(folder, rel), inside)
            recorded = _read_app(lambda rel: regeneration.recorded_file(folder, rel), inside)
            before, was = on_disk or recorded, recorded
            if before:
                break
        # The app on disk is the one that runs. The record counts only where that has no main_api.py.
        closed = before is not None and before.closed is not False
        #: Whether the app asked people to sign in: as it is, or when its generation was last recorded.
        self.asked = closed or was is not None and was.closed is not False
        #: The providers people signed in with: a backend that is generated without naming any keeps them.
        self.providers = before.providers if closed else []
        #: Whether the app to generate does.
        self.on = login_component or bool(accounts) or (accounts is None and closed)

    def say(self, read: Callable[[str], str | None], dry_run: bool = False) -> None:
        """Log what a run made, or with ``dry_run`` would make, of the sign-in of the app: one warning, or nothing when
        it is as asked for. ``read`` reads the output as the run leaves it, with the edits that it kept."""
        app = _read_app(read, self._inside)
        said = self._what_became(app, "would " if dry_run else "") if app else None
        if said:
            logger.warning("%s: %s", self.folder or os.curdir, said)

    def _what_became(self, app: _App, would: str) -> str | None:
        main = f"{self._inside}main_api.py"
        if app.closed is None:
            return (f"whether people sign in {'would depend' if would else 'depends'} on how you resolve the conflict in "
                    f"{main}: without the line accounts.install(app), {OPEN_TO_ALL}")
        if not app.closed and self.on:
            return (f"people do not sign in although {self._why}: {main} has no line accounts.install(app), which counts as "
                    f"your edit and is kept, so {OPEN_TO_ALL}. Put the line back with its import, or generate over the "
                    "app without keeping edits")
        if not app.closed:
            return (f"the app {'would not' if would else 'does not'} ask people to sign in any more: {OPEN_TO_ALL}; to "
                    "turn that on again, generate it with the option accounts=true") if self.asked else None
        if not self.on:
            return (f"people still sign in although accounts=false: {main} has the line accounts.install(app), which counts "
                    "as your edit and is kept. Take the line out, or generate over the app without keeping edits")
        lost = " or ".join(PROVIDER_LABELS[name] for name in self.providers if name not in app.providers)
        if lost:
            said = (f"people {would}still sign in, but no longer with {lost}: an account added by e-mail needs a link "
                    "from the administrator to choose a password")
        elif self._left_out:
            said = "people still sign in, as before"
        else:
            return None
        return f"{said}; the option {TURN_OFF}" if self._left_out else said
