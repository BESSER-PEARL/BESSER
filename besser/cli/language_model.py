"""What the two commands that call a language model share: where their API key comes from.

``spec-driven run`` and ``convert --from image`` are the only commands that reach a language model, and
each does so only when it is asked for by name. The key is read from the environment, never from an
option: a command line stays in the shell history and shows in the process list.
"""

from __future__ import annotations

import argparse
import os
from typing import Sequence

# Read when the provider's own variable is not set: the commands call different vendors, so with both set, the
# vendor's own variable holds the key that is meant for it.
SHARED_VARIABLE = "BESSER_API_KEY"


class _RefusedKeyOption(argparse.Action):
    """Refuses a key given as an option, without repeating it."""

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is not an option: put the key in the environment (the provider's own variable "
                     f"or {SHARED_VARIABLE}), where it stays out of the shell history")


def refuse_key_option(parser: argparse.ArgumentParser) -> None:
    """Give ``parser`` a hidden ``--api-key`` that says where the key goes: argparse's own message for an
    unknown option would print the key."""
    parser.add_argument("--api-key", action=_RefusedKeyOption, nargs="?", help=argparse.SUPPRESS)


def find_key(provider_variables: Sequence[str], *, shared: bool = True) -> tuple[str, str] | None:
    """The API key and the name of the variable that holds it, or ``None`` when none is set. Without ``shared``
    the shared variable is not read: it holds the key of another vendor.

    Raises:
        ValueError: No request header can carry it. The HTTP libraries say so too, but repeat the key.
    """
    for name in (*provider_variables, *([SHARED_VARIABLE] if shared else [])):
        key = os.environ.get(name, "").strip()
        if key:
            if not (key.isascii() and key.isprintable() and " " not in key):
                raise ValueError(f"{name} is not an API key: it holds a space, a line break or a character "
                                 "that is not ASCII")
            return key, name
    return None
