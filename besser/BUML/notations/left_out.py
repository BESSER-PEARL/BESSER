"""How the readers of a notation say what the B-UML model does not hold."""


class LeftOut:
    """What the model does not hold, collected by kind: ``views``: ``a, b``."""

    _NAMED = 6

    def __init__(self) -> None:
        self._found: dict[str, list[str]] = {}

    def add(self, kind: str, what: str) -> None:
        found = self._found.setdefault(kind, [])
        if what not in found:
            found.append(what)

    def messages(self) -> list[str]:
        """One message per kind, which names the first few."""
        return [f"{kind}: {', '.join(names[:self._NAMED])}"
                + (f" and {len(names) - self._NAMED} more" if len(names) > self._NAMED else "")
                for kind, names in self._found.items()]
