"""Boot a generated backend in this process and call every route its contract lists."""
import contextlib
import json
import logging
import os
import sys
import warnings

#: Modules a generated backend is made of; each app needs its own, so they leave ``sys.modules`` with it.
_APP_MODULES = ("main_api", "database", "database_update", "bal_stdlib", "pydantic_classes", "sql_alchemy", "extensions",
                "samples", "routers", "nn_runtime", "accounts", "sign_in_providers")
_VALUES = {"str": "a", "int": 1, "float": 1.5, "bool": True, "date": "2024-01-02", "datetime": "2024-01-02T03:04:05",
           "time": "10:00:00", "timedelta": 60, "any": "a"}


def forget_app_modules():
    for name in [name for name in sys.modules if name.partition(".")[0] in _APP_MODULES]:
        del sys.modules[name]


@contextlib.contextmanager
def booted(folder):
    """``(client, samples)`` of the backend generated into ``folder`` with ``tests=True``, on an empty database."""
    from fastapi.testclient import TestClient

    folder, cwd, path = str(folder), os.getcwd(), list(sys.path)
    database_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(folder, "boot_gate.db")
    os.chdir(folder)
    sys.path[:0] = [folder, os.path.join(folder, "tests")]
    forget_app_modules()
    disabled = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    engines = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import main_api
            import samples
            engines = [sys.modules["database"].SessionLocal.kw["bind"], sys.modules["sql_alchemy"].engine]
            with TestClient(main_api.app, raise_server_exceptions=False) as client:
                yield client, samples
    finally:
        for engine in engines:
            engine.dispose()
        logging.disable(disabled)
        forget_app_modules()
        sys.path[:] = path
        os.chdir(cwd)
        if database_url is None:
            del os.environ["DATABASE_URL"]
        else:
            os.environ["DATABASE_URL"] = database_url


def route_failures(folder) -> list[str]:
    """What goes wrong when every route of the contract is called with valid input; empty when all answer."""
    with open(os.path.join(str(folder), "api_contract.json"), encoding="utf-8") as file:
        contract = json.load(file)
    with booted(folder) as (client, samples):
        return _Caller(contract, client, samples).failures()


class _Caller:
    def __init__(self, contract, client, samples):
        self.contract, self.client, self.samples = contract, client, samples
        self.entities = {entity["name"]: entity for entity in contract["entities"]}
        self.found = []

    def failures(self) -> list[str]:
        for name, reason in self.samples.UNAVAILABLE.items():
            if "is an association class" not in reason and "is abstract" not in reason:
                self.found.append(f"no sample of {name}: {reason}")
        self.records, refused = self.samples.seed(self.client)
        self.found += refused.values()
        for entity in self.contract["entities"]:
            if entity["association_class"]:
                self.make_link(entity)
            elif entity["name"].lower() in self.samples.SAMPLES:
                self.create_with_required_fields_only(entity)
        self.call("GET", "/openapi.json")
        # Reads first, then writes, then what deletes.
        for method, ops in (("GET", None), ("PUT", None), ("POST", None), ("DELETE", ("remove",)),
                            ("DELETE", ("delete", "bulkDelete"))):
            for route in self.contract["routes"]:
                if route["method"] == method and (ops is None or route["op"] in ops):
                    self.call_route(route)
        return self.found

    def call(self, method, path, expect=(200,), **options):
        response = self.client.request(method, path, **options)
        if response.status_code not in expect:
            self.found.append(f"{method} {path} {options or ''}: {response.status_code} {response.text[:300]}")
            return None
        return response.json()

    def make_link(self, entity):
        """Link the last two objects through POST on the association class."""
        ends = {route["end"]: route["target"] for route in self.contract["routes"]
                if route.get("link") == entity["name"]}
        body = {}
        for field in entity["write"]:
            if field["name"] in ends:
                target = self.entities[ends[field["name"]]]
                if not self.records.get(target["name"].lower()):
                    return
                body[field["name"]] = self.records[target["name"].lower()][-1][target["primary_key"]]
            else:
                body[field["name"]] = _VALUES.get(field["type"]) or self.contract["enums"][field["type"]][0]
        link = self.call("POST", entity["path"], json=body)
        if link:
            self.records[entity["name"].lower()] = [link]

    def create_with_required_fields_only(self, entity):
        """What the client leaves out takes the model's default, or stays empty."""
        name = entity["name"].lower()
        if not self.records.get(name):
            return
        required = {field["name"] for field in entity["write"] if field["required"]}
        sample = self.payload(entity, self.records[name][0])
        fresh = self.samples.SAMPLES[name]["values"](1000)
        self.call("POST", entity["path"], json={field: fresh.get(field, sample.get(field)) for field in required})

    def expect_keys(self, route, record, *field_lists):
        """The answer of a route has the keys the contract lists, under the model's names; a record of an abstract
        class also has those of its own class."""
        wanted = {field["name"] for fields in field_lists for field in fields}
        abstract = self.entities[route["entity"]]["abstract"]
        if not isinstance(record, dict) or not (wanted <= set(record) if abstract else wanted == set(record)):
            keys = sorted(record) if isinstance(record, dict) else record
            self.found.append(f"{route['method']} {route['path']} answers {keys}, the contract says {sorted(wanted)}")

    def payload(self, entity, record):
        """A body for POST and PUT from a stored record: its attributes, and its links by end name."""
        body = {}
        for field in entity["write"]:
            if field["name"] in record:
                body[field["name"]] = record[field["name"]]
            elif f"{field['name']}_id" in record and not field["many"]:
                body[field["name"]] = record[f"{field['name']}_id"]
        return body

    def call_route(self, route):
        path = route["path"]
        if route["group"] == "system":
            self.call("GET", path)
            return
        entity = self.entities[route["entity"]]
        # No route creates a record of an abstract class: those of its subclasses are its records.
        records = (self.call("GET", entity["path"]) if entity["abstract"]
                   else self.records.get(entity["name"].lower()))
        if not records:
            return
        record = records[0]
        kind = {query["name"]: record[query["name"]] for query in route["query"] if query.get("match") == "class"}
        link = entity["association_class"]
        for part in entity["key"]:
            field = part.get("field", part["name"]) if link else entity["primary_key"]
            path = path.replace("{%s}" % part["name"], str(record[field]))
        op = route["op"]
        if route["group"] == "method":
            self.call("POST", path, (200,) if route["implemented"] else (501,), json={"params": {}}, params=kind)
        elif route["group"] == "relation":
            self.call_relation(route, path, entity)
        elif op == "list":
            answer = self.call("GET", path)
            if answer:
                self.expect_keys(route, answer[0], entity["read"])
            if entity["detailed"]:
                answer = self.call("GET", path, params={"detailed": True})
                if answer:
                    self.expect_keys(route, answer[0], entity["read"], entity["detailed"])
        elif op == "page":
            self.call("GET", path)
            self.call("GET", path, params={"detailed": True})
        elif op == "search":
            for query in route["query"]:
                attribute = query["name"].removesuffix(f"_{query['match']}" if query["match"] in ("from", "to") else "")
                value = record.get(attribute, _VALUES.get(query["type"]))
                found = self.call("GET", path, params={query["name"]: value})
                if found == [] and value is not None:
                    self.found.append(f"GET {path}?{query['name']}={value} finds nothing")
        elif op in ("get", "count"):
            answer = self.call("GET", path, params=kind)
            if op == "get" and answer:
                self.expect_keys(route, answer if link else answer.get(entity["name"].lower()), entity["read"])
        elif op == "update":
            self.call("PUT", path, json=self.payload(entity, record), params=kind)
        elif op == "create":
            pass  # seed() made the records with it
        elif op == "bulkCreate":
            # 422: the class has a required to-many end, which the bulk route refuses by design.
            self.call("POST", path, (200, 422), json=[])
            unique = any(field["name"] == entity["primary_key"] for field in entity["write"])
            if not unique:
                self.call("POST", path, (200, 422, 400), json=[self.payload(entity, record)])
        elif op in ("delete", "bulkDelete"):
            body = {"json": []} if op == "bulkDelete" else {}
            # 409: a related record still requires this one; 404: it was deleted with its whole.
            self.call("DELETE", path, (200, 404, 409), params=kind, **body)

    def call_relation(self, route, path, entity):
        if route["op"] == "list":
            self.call("GET", path)
            return
        target = self.entities[route["target"]]
        others = self.records.get(target["name"].lower())
        if not others:
            return
        path = path.replace("{%s}" % route["path_params"][1]["name"], str(others[-1][target["primary_key"]]))
        # 400: the link exists already; 422: a link needs its attributes; 409: a lower bound; 404: no such link.
        self.call(route["method"], path, (200, 400, 422) if route["op"] == "add" else (200, 404, 409))
