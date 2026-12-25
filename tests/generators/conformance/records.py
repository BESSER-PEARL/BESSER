"""What the apps that store records in tables have in common."""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from tests.generators.conformance.app import App, Refused


@dataclass(frozen=True)
class Record:
    """A stored record. ``cls`` is the class it was read as: a dog read as an animal is the same record."""

    root: str
    key: object
    cls: str = field(compare=False)


class StoredApp(App):
    def record(self, cls: str, key) -> Record:
        class_ = self.class_(cls)
        roots = [parent for parent in class_.all_parents() if not parent.parents() and not parent.is_abstract]
        return Record((roots or [class_])[0].name, key, cls)


_COLUMN_VALUES = {"INTEGER": int, "FLOAT": (int, float), "BOOLEAN": bool, "DATE": date, "TIME": time,
                  "DATETIME": (datetime, timedelta), "TEXT": str, "VARCHAR": str}


def check_column(declared: str, value) -> None:
    """Refuse a value that the declared type of a column excludes. SQLite, on which the tests run, stores any
    value in any column; the other databases do not."""
    match = re.match(r"(\w+)(?:\((\d+)\))?", declared)
    kind, length = match.group(1).upper(), match.group(2)
    if value is None or kind not in _COLUMN_VALUES:
        return
    if not isinstance(value, _COLUMN_VALUES[kind]) or (isinstance(value, bool) and kind != "BOOLEAN"):
        raise Refused(f"{value!r} in a column {declared}")
    if length and len(value) > int(length):
        raise Refused(f"{value!r} is too long for {declared}")
