from typing import get_type_hints

from pydantic import ValidationError

from besser.generators.pydantic_classes import PydanticGenerator
from tests.generators.conformance.app import NotMeaningful, Refused, is_link
from tests.generators.conformance.apps.python_classes import ObjectsApp, load


class PydanticApp(ObjectsApp):
    """Schemas: a record holds what it was made with, and a linked record knows nothing of it. Links between many
    are lists of ids."""

    def start(self):
        PydanticGenerator(self.model, output_dir=str(self.folder)).generate()
        self.module = load(self.folder / "pydantic_classes.py", self.module_name)
        self.by_id = {}

    def make(self, cls, **values):
        type_ = getattr(self.module, cls)
        given = self.given(cls, values)
        hints = get_type_hints(type_)
        for name, value in given.items():
            if is_link(self.member(cls, name)) and "int" in str(hints.get(name)):
                given[name] = [one.id for one in value] if isinstance(value, list) else value.id
        if "id" in type_.model_fields:  # the key a class without one is given
            given.setdefault("id", len(self.by_id) + 1)
        try:
            record = type_(**given)
        except (ValidationError, TypeError) as error:
            raise Refused(str(error)) from None
        self.by_id[getattr(record, "id", None)] = record
        return record

    def get(self, record, name):
        cls = type(record).__name__
        member = self.member(cls, name)
        if not is_link(member):
            return super().get(record, name)
        if name not in record.model_fields_set and (member.multiplicity.max > 1 or self.is_linked(record)):
            raise NotMeaningful  # the other record says it
        value = getattr(record, name)
        ids = isinstance(value, list) and value and isinstance(value[0], int)
        return [self.by_id[one] for one in value] if ids else value

    def is_linked(self, record):
        """Whether another record was made with a link to this one."""
        return any(record is one for other in self.by_id.values() for name in type(other).model_fields
                   for value in [getattr(other, name)] for one in (value if isinstance(value, list) else [value]))

    def change(self, record, **values):
        try:
            for name, value in values.items():
                setattr(record, name, value)
        except (ValidationError, AttributeError) as error:
            raise Refused(str(error)) from None

    def offers(self, cls, name):
        type_ = getattr(self.module, cls)
        return name in type_.model_fields or hasattr(type_, name)

    def call(self, record, method, **arguments):
        raise NotMeaningful  # a schema has no methods

    def all(self, cls):
        raise NotMeaningful
