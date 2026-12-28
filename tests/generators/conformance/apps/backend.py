import json

from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import booted
from tests.generators.conformance.app import Refused, from_json, is_link, to_json
from tests.generators.conformance.records import StoredApp


class BackendApp(StoredApp):
    """The API, used as a client does: JSON over HTTP, by the routes its contract lists."""

    def start(self):
        BackendGenerator(self.model, output_dir=str(self.folder), tests=True).generate()
        self.contract = json.loads((self.folder / "api_contract.json").read_text(encoding="utf-8"))
        self.entities = {entity["name"]: entity for entity in self.contract["entities"]}
        self._booted = booted(self.folder)
        self.client, _ = self._booted.__enter__()

    def stop(self):
        self._booted.__exit__(None, None, None)

    def request(self, method, path, **options):
        response = self.client.request(method, path, **options)
        if response.status_code in (400, 404, 405, 409, 422):
            raise Refused(f"{response.status_code} {response.text[:300]}")
        assert response.status_code == 200, f"{method} {path} {options}: {response.status_code} {response.text[:500]}"
        return response.json()

    def path(self, record):
        key = record.key if isinstance(record.key, tuple) else (record.key,)
        return self.entities[record.cls]["path"] + "".join(f"{part}/" for part in key)

    @staticmethod
    def fields(cls, answer):
        """An answer is the fields of the record, or an object with them under the name of the class and with the
        ids of the linked records next to it."""
        fields = answer.get(cls.lower())
        return {**{name: value for name, value in answer.items() if name != cls.lower()}, **fields} if isinstance(
            fields, dict) else answer

    def as_record(self, cls, answer):
        entity, answer = self.entities[cls], self.fields(cls, answer)
        if entity["association_class"]:
            return self.record(cls, tuple(answer[part["name"]] for part in entity["key"]))
        return self.record(cls, answer[entity["primary_key"]])

    @staticmethod
    def body(values):
        def written(value):
            if isinstance(value, list):
                return [written(one) for one in value]
            return value.key if hasattr(value, "key") else to_json(value)
        return {name: written(value) for name, value in values.items()}

    def make(self, cls, **values):
        return self.as_record(cls, self.request("POST", self.entities[cls]["path"], json=self.body(values)))

    def answer(self, record):
        return self.fields(record.cls, self.request("GET", self.path(record)))

    def get(self, record, name):
        member, answer = self.member(record.cls, name), self.answer(record)
        if not is_link(member):
            return from_json(member, answer[name])
        ids = next((answer[key] for key in (f"{name}_ids", f"{member.type.name.lower()}_ids") if key in answer), None)
        if ids is not None:
            return [self.record(member.type.name, key) for key in ids]
        if f"{name}_id" in answer:
            key = answer[f"{name}_id"]
            return None if key is None else self.record(member.type.name, key)
        detailed = self.request("GET", self.entities[record.cls]["path"], params={"detailed": True})
        linked = next(one for one in detailed if self.as_record(record.cls, one) == record)[name]
        return None if linked is None else self.as_record(member.type.name, linked)

    def change(self, record, **values):
        entity, answer = self.entities[record.cls], self.answer(record)
        body = {field["name"]: answer[field["name"]] for field in entity["write"] if field["name"] in answer}
        self.request("PUT", self.path(record), json={**body, **self.body(values)})

    def delete(self, record):
        self.request("DELETE", self.path(record))

    def exists(self, record):
        try:
            self.answer(record)
        except Refused:
            return False
        return True

    def all(self, cls):
        return [self.as_record(cls, answer) for answer in self.request("GET", self.entities[cls]["path"])]

    def offers(self, cls, name):
        entity = self.entities[cls]
        names = {field["name"] for key in ("read", "write", "detailed", "record_ids") for field in entity[key]}
        routes = {route.get("end") or route["op"] for route in self.contract["routes"]
                  if route["entity"] == cls and route["group"] in ("relation", "method")}
        return bool({name, f"{name}_id", f"{name}_ids"} & (names | routes))

    def shows_publicly(self, record, name):
        return name in self.answer(record)

    def call(self, record, method, **arguments):
        answer = self.request("POST", f"{self.path(record)}methods/{method}/", json={"params": arguments})
        returned = next(one for one in self.class_(record.cls).methods if one.name == method)
        return from_json(returned, answer["result"])  # the result is told as text

    def keeps_link(self, association, ends):
        path = f"/{association.lower()}/"
        if self.client.get(path).status_code == 404:
            return False
        self.request("POST", path, json=self.body(ends))
        return len(self.request("GET", path)) == 1
