import importlib.util
import sys
from enum import Enum
from typing import get_type_hints

from besser.BUML.metamodel.structural import Enumeration
from besser.generators.python_classes import PythonGenerator
from tests.generators.conformance.app import App, NotMeaningful, Refused, check_type, is_link


def load(path, name):
    """The generated module at ``path``, imported as ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # pydantic and SQLAlchemy read annotations from there
    spec.loader.exec_module(module)
    return module


class ObjectsApp(App):
    """Generated Python classes whose records are plain objects: nothing is stored."""

    module_name = "generated_classes"

    def stop(self):
        sys.modules.pop(self.module_name, None)

    def given(self, cls, values):
        """``values`` with the literals of enumerations as members and links in the collection the class takes."""
        converted = {}
        for name, value in values.items():
            member = self.member(cls, name)
            if isinstance(member.type, Enumeration):
                value = ([self.literal(member.type, one) for one in value] if isinstance(value, list)
                         else self.literal(member.type, value))
            converted[name] = value
        return converted

    def literal(self, enumeration, name):
        return getattr(getattr(self.module, enumeration.name), name, name)

    @staticmethod
    def told(value):
        if isinstance(value, (set, frozenset, list, tuple)):
            return [ObjectsApp.told(one) for one in value]
        return value.name if isinstance(value, Enum) else value

    def get(self, record, name):
        return self.told(getattr(record, name))

    def offers(self, cls, name):
        return hasattr(getattr(self.module, cls), name)

    def shows_publicly(self, record, name):
        return hasattr(record, name)

    def call(self, record, method, **arguments):
        return getattr(record, method)(**arguments)

    def refuses_a_twin(self, cls, **values):
        raise NotMeaningful


class PythonApp(ObjectsApp):
    def start(self):
        PythonGenerator(self.model, output_dir=str(self.folder)).generate()
        self.module = load(self.folder / "classes.py", self.module_name)
        self.made = []

    def make(self, cls, **values):
        type_ = getattr(self.module, cls)
        values = self.given(cls, values)
        annotations = get_type_hints(type_.__init__)
        for name, value in values.items():
            member = self.member(cls, name)
            if is_link(member):
                values[name] = set(value) if isinstance(value, list) else value
            elif name in annotations:
                check_type(annotations[name], value)
        try:
            record = type_(**values)
        except (TypeError, ValueError) as error:
            raise Refused(str(error)) from None
        self.made.append(record)
        return record

    def change(self, record, **values):
        try:
            for name, value in values.items():
                setattr(record, name, value)
        except AttributeError as error:
            raise Refused(str(error)) from None

    def all(self, cls):
        return [record for record in self.made if isinstance(record, getattr(self.module, cls))]
