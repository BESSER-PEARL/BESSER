"""Read the tokens in a Component stereotype string."""

import re


def _normalise_token(token: str) -> str:
    return token.strip().strip("«»").strip("\"'").lower()


def tokenise_component_stereotype(raw: str | None) -> list[str]:
    if not isinstance(raw, str):
        return []
    return [token for part in re.split(r"[,\s]+", raw) if (token := _normalise_token(part))]
