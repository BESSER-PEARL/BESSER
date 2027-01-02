"""Open a page in the user's browser, when there is a user to see it."""

from __future__ import annotations

import argparse
import os
import sys


def open_for_user(url: str, args: argparse.Namespace) -> bool:
    """Open ``url`` in the browser and say whether it was: never with ``--json``, in CI, or when standard
    output is not a terminal (a script or a coding agent runs the command)."""
    if getattr(args, "json", False) or os.environ.get("CI") or not sys.stdout.isatty():
        return False
    import webbrowser

    return webbrowser.open(url)
