"""A delivered Vite frontend must not call a fixed local backend address.

Once the app is deployed (its Docker image, a test link, Render), a page that calls
``http://localhost:8000`` calls the visitor's own machine and gets no data. The
screen check cannot see it: it starts the backend on the ports the bundle names.
The deterministic rewrite (``scaffold_repair.rewrite_api_base``) converts a declared
base address for free, in the Phase 3 sweep and at packaging; this check reports
what it cannot convert (an address inside a request URL, an object value), read
from the files as that rewrite would leave them.
"""

from __future__ import annotations

import os

from besser.spec_driven_agent.repair.scaffold_repair import find_vite_frontends, unconverted_api_addresses

API_ADDRESS_PREFIX = "api address:"
# TypeScript knows import.meta.env only from Vite's types.
_TYPESCRIPT_HINT = (" TypeScript needs Vite's types for it: a src/vite-env.d.ts holding "
                    "/// <reference types=\"vite/client\" />.")
# Lines named per file; the rest are counted, so one file cannot flood the finding.
_MAX_LINES_NAMED = 3


def _lines(lines: list[int]) -> str:
    named = ", ".join(str(line) for line in lines[:_MAX_LINES_NAMED])
    more = len(lines) - _MAX_LINES_NAMED
    return f"lines {named} and {more} more" if more > 0 else f"line{'s' if len(lines) > 1 else ''} {named}"


def collect_api_address_issues(output_dir: str) -> list[str]:
    """One ``api address:`` finding per frontend file that still calls a local backend address."""
    issues = []
    for frontend_dir in find_vite_frontends(output_dir):
        for rel, calls in sorted(unconverted_api_addresses(frontend_dir).items()):
            path = os.path.relpath(os.path.join(frontend_dir, rel), output_dir).replace("\\", "/")
            first_line, address = calls[0]
            issues.append(
                f"{API_ADDRESS_PREFIX} {path}:{first_line} calls the backend at {address} "
                f"({_lines([line for line, _ in calls])}), a fixed local address: once the app is deployed "
                "(its Docker image, a test link, Render) the page calls the visitor's own computer and gets no "
                "data. Declare the API address once, as const API_BASE = import.meta.env.VITE_API_URL || "
                "\"http://localhost:8000\", and build every request URL from API_BASE."
                + (_TYPESCRIPT_HINT if path.endswith((".ts", ".tsx")) else "")
            )
    return issues
