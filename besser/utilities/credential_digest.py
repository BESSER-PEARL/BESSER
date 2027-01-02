"""Recognise a credential seen before without keeping it."""

from __future__ import annotations

import hashlib


def credential_digest(*credentials: str, salt: bytes) -> str:
    """The same text for the same credentials and ``salt``, from which nobody finds them back.

    scrypt, made for secrets: each guess costs 16 MB and some 20 ms, and so does each call. ``salt`` is
    random and never leaves the process, so a digest means nothing outside it.
    """
    # The length before each one keeps ("ab", "c") apart from ("a", "bc").
    raws = [credential.encode("utf-8") for credential in credentials]
    framed = b"".join(str(len(raw)).encode("ascii") + b":" + raw for raw in raws)
    return hashlib.scrypt(framed, salt=salt, n=2 ** 14, r=8, p=1).hex()
