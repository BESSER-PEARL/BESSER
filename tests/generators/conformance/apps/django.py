import json
import subprocess
import sys
from pathlib import Path

from besser.generators.django import DjangoGenerator
from tests.generators.conformance.app import NotMeaningful, PYTHON_TYPES, Refused, from_json, is_link, to_json
from tests.generators.conformance.records import Record, StoredApp


class DjangoApp(StoredApp):
    """The models and the forms made from them, in a process of their own: Django loads one app per process."""

    def start(self):
        generator = DjangoGenerator(self.model, project_name="shopsite", app_name="shop", output_dir=str(self.folder))
        code = self.folder / "shopsite" / "shop"
        code.mkdir(parents=True)
        (code / "__init__.py").touch()
        generator.generate_models()
        self.errors = open(self.folder / "stderr.log", "w+", encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).parents[1] / "django_process.py"), str(code.parent)], text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors)
        if self.process.stdout.readline().strip() != "ready":
            self.process.wait()
            self.errors.seek(0)
            raise AssertionError(f"the app does not start: {self.errors.read()[-1500:]}")

    def stop(self):
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.process.stdout.close()
        self.errors.close()

    def ask(self, verb, *arguments):
        self.process.stdin.write(json.dumps([verb, arguments]) + "\n")
        self.process.stdin.flush()
        answer = json.loads(self.process.stdout.readline())
        if "refused" in answer:
            raise Refused(answer["refused"])
        assert "error" not in answer, answer["error"]
        return answer["value"]

    def written(self, value):
        if isinstance(value, list):
            return [self.written(one) for one in value]
        return {"cls": value.cls, "key": value.key} if isinstance(value, Record) else to_json(value)

    def told(self, value):
        if isinstance(value, list):
            return [self.told(one) for one in value]
        return self.record(value["cls"], value["key"]) if isinstance(value, dict) else value

    def make(self, cls, **values):
        return self.told(self.ask("make", cls, self.form(cls, values)))

    def form(self, cls, values):
        """``values`` as a browser sends them: text, JSON where the page has a JSON field, and nothing for a box
        that is not ticked."""
        sent = {}
        for name, value in values.items():
            member = self.member(cls, name)
            if member.type.name in ("str", "bool") and not isinstance(value, (list, PYTHON_TYPES[member.type.name])):
                raise NotMeaningful
            sent[name] = self.written(value)
            if member.type.name == "any" or (isinstance(value, list) and not is_link(member)):
                sent[name] = json.dumps(sent[name])
        if any(attribute.type.name == "bool" and attribute.name not in values
               and attribute.default_value is None for attribute in self.class_(cls).all_attributes()):
            raise NotMeaningful
        return sent

    def change(self, record, **values):
        self.ask("change", self.written(record), self.form(record.cls, values))

    def get(self, record, name):
        value, member = self.ask("get", self.written(record), name), self.member(record.cls, name)
        return self.told(value) if is_link(member) else from_json(member, value)

    def delete(self, record):
        self.ask("delete", self.written(record))

    def exists(self, record):
        return self.ask("exists", self.written(record))

    def all(self, cls):
        return self.told(self.ask("all", cls))

    def offers(self, cls, name):
        return self.ask("offers", cls, name)

    def shows_publicly(self, record, name):
        return self.ask("shows_publicly", self.written(record), name)

    def call(self, record, method, **arguments):
        return self.ask("call", self.written(record), method, arguments)
