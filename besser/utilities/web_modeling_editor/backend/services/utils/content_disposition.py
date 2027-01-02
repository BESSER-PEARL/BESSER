"""The Content-Disposition header of a file download."""

import os
import re
import unicodedata
import urllib.parse


def attachment(file_name: str) -> str:
    """The Content-Disposition of a download. HTTP headers are latin-1: a name
    outside ASCII (a model called ``数据``) is sent as RFC 6266's UTF-8
    ``filename*``, with an ASCII ``filename`` for older clients."""
    if file_name.isascii():
        return f'attachment; filename="{file_name}"'
    stem, ext = os.path.splitext(file_name)
    # An accented letter keeps its base letter: ``médicale`` -> ``medicale``.
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    fallback = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "download"
    return (f'attachment; filename="{fallback}{ext}"; '
            f"filename*=UTF-8''{urllib.parse.quote(file_name)}")
