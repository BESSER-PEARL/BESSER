import json
from datetime import datetime, time

from jsonschema import Draft7Validator, FormatChecker

from besser.generators.json import JSONSchemaGenerator
from tests.generators.conformance.app import App, NotMeaningful, Refused, from_json, is_link, to_json


class Document:
    """One JSON object of a class, with the documents it was made with."""

    def __init__(self, cls, data, links):
        self.cls, self.data, self.links = cls, data, links


class _Text:
    """An attribute of a temporal type, for ``from_json``."""

    def __init__(self, type_name):
        self.type = type("Type", (), {"name": type_name})


FORMATS = FormatChecker(formats=())
for _format, _type in {"date": "date", "time": "time", "date-time": "datetime", "duration": "timedelta"}.items():
    def _check(value, type_name=_type):
        return not isinstance(value, str) or from_json(_Text(type_name), value) is not None
    FORMATS.checks(_format, raises=ValueError)(_check)


class JSONSchemaApp(App):
    def start(self):
        JSONSchemaGenerator(self.model, output_dir=str(self.folder)).generate()
        self.schema = json.loads((self.folder / "json_schema.json").read_text(encoding="utf-8"))
        Draft7Validator.check_schema(self.schema)

    def properties(self, cls):
        """The declared properties of a class, with the ones of the classes it refers to with ``allOf``."""
        found, pending = {}, [self.schema["definitions"][cls]]
        while pending:
            part = pending.pop()
            if "$ref" in part:
                part = self.schema["definitions"][part["$ref"].rsplit("/", 1)[1]]
            found.update(part.get("properties", {}))
            pending += part.get("allOf", [])
        return found

    def make(self, cls, **values):
        links = {name: value for name, value in values.items() if is_link(self.member(cls, name))}
        data = {name: [one.data for one in value] if isinstance(value, list) else value.data
                for name, value in links.items()}
        data.update({name: to_json(value) for name, value in values.items() if name not in links})
        schema = {**self.schema["definitions"].get(cls, {"not": {}}), "definitions": self.schema["definitions"]}
        errors = list(Draft7Validator(schema, format_checker=FORMATS).iter_errors(data))
        if errors:
            raise Refused(errors[0].message)
        return Document(cls, data, links)

    def get(self, record, name):
        declared = self.properties(record.cls)[name]
        if is_link(self.member(record.cls, name)):
            if name not in record.links:
                raise NotMeaningful  # the other document says it
            return record.links[name]
        value = from_json(self.member(record.cls, name), record.data.get(name, declared.get("default")))
        # The format of a time needs an offset; a default without one is written as UTC
        return value.replace(tzinfo=None) if isinstance(value, (datetime, time)) else value

    def change(self, record, **values):
        if all(self.properties(record.cls)[name].get("readOnly") for name in values):
            raise Refused("readOnly")
        record.data.update(values)

    def offers(self, cls, name):
        return name in self.properties(cls)

    def shows_publicly(self, record, name):
        return name in self.properties(record.cls)

    def refuses_a_twin(self, cls, **values):
        raise NotMeaningful  # a schema sees one document
