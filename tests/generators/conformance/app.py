"""The generated code behind the verbs the concepts use. One subclass per generator, in ``apps/``."""

import contextlib
import re
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, TypeAdapter, ValidationError

from besser.BUML.metamodel.structural import Class, DomainModel, Enumeration, Property

PYTHON_TYPES = {"str": str, "int": int, "float": float, "bool": bool, "date": date, "time": time,
                "datetime": datetime, "timedelta": timedelta, "any": Any}


class Refused(Exception):
    """The generated code did not accept what it was given."""


class NotMeaningful(Exception):
    """The question has no answer for this kind of code: a schema deletes nothing."""


class App:
    """Code generated from ``model`` into ``folder``. A record is whatever ``make`` returns; two are equal when
    they stand for the same one."""

    def __init__(self, model: DomainModel, folder: Path):
        self.model, self.folder = model, folder

    @classmethod
    @contextlib.contextmanager
    def running(cls, model: DomainModel, folder: Path) -> Iterator["App"]:
        """Generate, load and start the code."""
        app = cls(model, folder)
        app.start()
        try:
            yield app
        finally:
            app.stop()

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        pass

    # ── verbs ──
    def make(self, cls: str, **values) -> Any:
        """A new record. ``values`` are Python values, records and lists of them. Raises ``Refused``."""
        raise NotImplementedError

    def get(self, record: Any, name: str) -> Any:
        """The value of an attribute (an enumeration's literal by name), or the linked record or list of records."""
        raise NotImplementedError

    def change(self, record: Any, **values) -> None:
        """Give an existing record other values. Raises ``Refused``."""
        raise NotImplementedError

    def delete(self, record: Any) -> None:
        raise NotMeaningful

    def exists(self, record: Any) -> bool:
        raise NotMeaningful

    def all(self, cls: str) -> list:
        """The stored records of a class, oldest first."""
        raise NotMeaningful

    def offers(self, cls: str, name: str) -> bool:
        """Whether code that uses the class finds the member ``name``."""
        raise NotImplementedError

    def shows_publicly(self, record: Any, name: str) -> bool:
        """Whether code outside the class can read the value."""
        raise NotImplementedError

    def call(self, record: Any, method: str, **arguments) -> Any:
        raise NotMeaningful

    def keeps_link(self, association: str, ends: dict) -> bool:
        """Whether a link of an association with more than two ends is stored."""
        return False

    # ── questions asked with them ──
    def refuses(self, cls: str, **values) -> bool:
        try:
            self.make(cls, **values)
        except Refused:
            return True
        return False

    def refuses_a_twin(self, cls: str, **values) -> bool:
        """Whether a record is refused because of one that is stored."""
        return self.refuses(cls, **values)

    def cannot_change(self, record: Any, **values) -> bool:
        before = {name: self.get(record, name) for name in values}
        try:
            self.change(record, **values)
        except Refused:
            return True
        return before == {name: self.get(record, name) for name in values}

    def cannot_delete(self, record: Any) -> bool:
        try:
            self.delete(record)
        except Refused:
            return True
        return False

    def says(self, text: str) -> bool:
        """Whether a generated file holds the text."""
        return any(text in re.sub(r"\s+", " ", path.read_text(encoding="utf-8", errors="ignore"))
                   for path in sorted(self.folder.rglob("*")) if path.is_file())

    # ── the model ──
    def class_(self, name: str) -> Class:
        return self.model.get_class_by_name(name)

    def member(self, cls: str, name: str) -> Property:
        owner = self.class_(cls)
        return next(member for member in (*owner.all_attributes(), *owner.all_association_ends(), *(
            owner.association.ends if hasattr(owner, "association") else ())) if member.name == name)


def is_link(member: Property) -> bool:
    return isinstance(member.type, Class)


def from_json(member: Property, value: Any) -> Any:
    """The Python value of an attribute read from JSON."""
    if value is None or isinstance(member.type, Enumeration):
        return value
    of = PYTHON_TYPES[member.type.name]
    return TypeAdapter(list[of] if isinstance(value, list) else of).validate_python(value)


def to_json(value: Any) -> Any:
    """``value`` as a client writes it in JSON."""
    return TypeAdapter(Any).dump_python(value, mode="json")


def check_type(annotation: Any, value: Any) -> None:
    """Refuse a value the annotation excludes: plain code states its types there and does not check them."""
    try:
        TypeAdapter(annotation, config=ConfigDict(arbitrary_types_allowed=True)).validate_python(value, strict=True)
    except ValidationError as error:
        raise Refused(str(error)) from None
