"""The ``.gitignore`` and ``.dockerignore`` files that generators write: one the user has keeps every line."""

from besser.utilities.three_way_merge import lf

IGNORE_FILES = (".gitignore", ".dockerignore")


def with_missing_lines(kept: str, generated: str) -> str:
    """``kept``, an ignore file, with the lines of ``generated`` that it lacks above its own: the last line that
    matches a file decides, so a line of the user's own wins."""
    lines = {line.rstrip() for line in kept.splitlines()}
    missing = "\n".join(line for line in generated.splitlines() if line not in lines)
    return f"{missing}\n{kept}" if missing and kept else missing or kept


def joined_with_users(rel: str, found: bytes, generated: bytes) -> "bytes | None":
    """The user's file ``found`` at ``rel`` with the lines of the generated one that it lacks. ``None`` when it is not
    an ignore file."""
    if rel.rpartition("/")[2] not in IGNORE_FILES:
        return None
    # Any bytes: the names in it can be in another encoding
    kept = lf(found.decode("utf-8-sig", errors="surrogateescape").encode("utf-8", errors="surrogateescape"))
    joined = with_missing_lines(kept.decode("utf-8", errors="surrogateescape"), generated.decode("utf-8"))
    return joined.encode("utf-8", errors="surrogateescape")
