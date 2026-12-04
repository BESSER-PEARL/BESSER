"""The Clinic comparison task: model, task text, execution-based scorer and a reference solution.

The scorer boots the generated backend from a fresh copy with its own database on a local port,
writes and reads real data over HTTP, and finds the routes the task leaves open in the app's own
OpenAPI document. It runs the generated code in a plain subprocess with a scrubbed environment: it is
not confined, unlike the Shelf scorer (``probe_api_scenario``), which uses the Linux sandbox where one exists.

Per-requirement checks (``requirement_checks``) split the same task into one black-box check per clause,
each on its own fresh doctors, so that a judge blocker can be set against the clause it names. They are the
oracle for adjudicating live ``requirement partial`` blockers (plan ticket S04):

* ``overlap_refused``: (a) starting inside, ending inside, contained, containing, exact duplicate, and
  overlapping a completed appointment are refused with 409 or 422.
* ``same_end_start_allowed``: (a) an appointment that starts when another ends, or ends when another starts.
* ``other_doctor_and_cancelled_never_block``: (a) the same slot for another doctor, a slot overlapping a
  cancelled appointment, and a new appointment whose own status is cancelled are all accepted.
* ``schedule_by_date``: (b) the route found in OpenAPI by its `date` query parameter returns exactly that
  doctor's appointments starting that day (not another doctor's, not another day's), earliest first.
* ``cancel_frees_slot``: (c) the cancel route answers 2xx, the appointment then reads cancelled, and a new
  appointment may take its slot.
* ``status_values``: each of scheduled, cancelled and completed is stored and read back; another value is refused.
* ``concurrent_create``: two overlapping POSTs for one doctor sent in parallel, several rounds; fails if
  both are stored (an overlap persists), and fails ``incomplete:`` when a request got no answer, or a 2xx answer
  has no readable id or its appointment does not read back (no evidence either way).
* ``starter_crud``: the starter's own CRUD surface (create, read, list, count, paginated, search, update,
  bulk create, bulk delete, delete, the relationship routes) on data no clause of the task refuses.

Scoring rules for adjudicating a ``requirement partial`` blocker, fixed before any verdict was read:

1. A partial whose judge note gives a race or concurrency window is right only if ``concurrent_create`` fails
   (an overlap persists).
2. An "existing CRUD keeps working" partial is right only if ``starter_crud`` fails on the delivered app.
3. Any other partial is right only if the check of the clause its requirement text names fails.
4. A blocker whose requirement text names no clause (``adjudication_check`` returns None), or an app that does
   not boot, is not adjudicated.
   Added after review, after the first verdicts were read (it can only withdraw a verdict, never flip one): nor is
   a blocker whose check reports an ``incomplete:`` failure (it could not observe the app).

R-ids differ per run, so the clause is found from the requirement text, never from the id.
"""

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateTimeType, DomainModel, Enumeration, EnumerationLiteral, IntegerType,
    Multiplicity, Property, StringType,
)

TASK = """Extend this generated FastAPI application while preserving its existing CRUD API and model.
The domain is a clinic: Patient, Doctor and Appointment (start datetime, durationMinutes, status
scheduled, cancelled or completed; each appointment belongs to one patient and one doctor).
(a) Creating an appointment must be refused with HTTP 409 or 422 when it overlaps another
    non-cancelled appointment of the same doctor. Two appointments overlap when each starts before the
    other ends. An appointment that starts exactly when another ends is not an overlap. Other doctors'
    appointments and cancelled appointments never block. Creating an appointment whose own status is
    cancelled is always allowed.
(b) Add a GET endpoint that takes the doctor's id as a path parameter and the day as a query parameter
    named `date` (YYYY-MM-DD). It returns a JSON array of that doctor's appointments starting on that
    day, earliest start first. Each element carries the appointment's `id`. Choose the path yourself.
(c) POST /appointment/{id}/cancel/ sets the appointment's status to cancelled and answers 2xx. The
    slot is then free: a new appointment may take it.
Read values from the database. Verify the behavior by exercising the API.
"""

DAY = "2030-03-04"
BLOCKED = (409, 422)


def clinic_model() -> DomainModel:
    status = Enumeration(name="AppointmentStatus", literals={
        EnumerationLiteral(name=name) for name in ("scheduled", "cancelled", "completed")})
    patient = Class(name="Patient", attributes={Property(name="name", type=StringType)})
    doctor = Class(name="Doctor", attributes={Property(name="name", type=StringType),
                                              Property(name="specialty", type=StringType)})
    appointment = Class(name="Appointment", attributes={
        Property(name="start", type=DateTimeType), Property(name="durationMinutes", type=IntegerType),
        Property(name="status", type=status)})

    def many_to_one(name, one, role):
        return BinaryAssociation(name=name, ends={
            Property(name="appointments", type=appointment, multiplicity=Multiplicity(0, "*")),
            Property(name=role, type=one, multiplicity=Multiplicity(1, 1))})

    return DomainModel(name="Clinic", types={patient, doctor, appointment, status}, associations={
        many_to_one("Books", patient, "patient"), many_to_one("Attends", doctor, "doctor")})


# ----------------------------------------------------------------------------------------------
# Scorer
# ----------------------------------------------------------------------------------------------

def _backend_dir(workspace: Path) -> Path | None:
    found = sorted(path.parent for path in workspace.rglob("main_api.py")
                   if not {"node_modules", "venv", ".git"} & set(path.relative_to(workspace).parts))
    return found[0] if len(found) == 1 else None


def _record(body):
    """The object an endpoint returned: itself, or the single object it is wrapped in."""
    if isinstance(body, dict) and "id" not in body and "status" not in body:
        inner = [value for value in body.values() if isinstance(value, dict)]
        return inner[0] if len(inner) == 1 else body
    return body


def _record_id(body):
    value = _record(body).get("id") if isinstance(_record(body), dict) else None
    return value if isinstance(value, int) else None


def _day_route(spec: dict) -> str | None:
    """A GET path with a path parameter and a `date` query parameter, other than the CRUD ones."""
    found = []
    for path, operations in spec.get("paths", {}).items():
        get = operations.get("get") or {}
        params = {(p.get("in"), p.get("name")) for p in get.get("parameters", []) + operations.get("parameters", [])}
        if ("query", "date") in params and any(kind == "path" for kind, _ in params):
            found.append(path)
    found.sort(key=lambda path: ("doctor" not in path.lower(), path))
    return found[0] if found else None


class _Failures(list):
    def check(self, ok, message):
        if not ok:
            self.append({"index": len(self), "message": message})
        return ok


def _scenario(client: httpx.Client, spec: dict, failures: _Failures) -> None:
    def create(path, body):
        return client.post(path, json=body)

    def make(path, body, what):
        response = create(path, body)
        failures.check(response.status_code in (200, 201), f"{what}: expected 2xx, got {response.status_code}")
        return _record_id(response.json()) if response.headers.get("content-type", "").startswith("application/json") else None

    for entity in ("patient", "doctor", "appointment"):
        if not failures.check(f"/{entity}/" in spec.get("paths", {}), f"the CRUD path /{entity}/ is gone"):
            return
    patient = make("/patient/", {"name": "Pat"}, "create patient")
    doctor = make("/doctor/", {"name": "Dr One", "specialty": "GP"}, "create doctor")
    other = make("/doctor/", {"name": "Dr Two", "specialty": "GP"}, "create second doctor")
    if None in (patient, doctor, other):
        return

    def appointment(doctor_id, time, minutes, status="scheduled", day=DAY):
        return {"start": f"{day}T{time}:00", "durationMinutes": minutes, "status": status,
                "patient": patient, "doctor": doctor_id}

    def accepted(what, *args, **kwargs):
        return make("/appointment/", appointment(*args, **kwargs), what)

    def refused(what, *args, **kwargs):
        response = create("/appointment/", appointment(*args, **kwargs))
        failures.check(response.status_code in BLOCKED, f"{what}: expected 409 or 422, got {response.status_code}")

    nine = accepted("first appointment 09:00-09:30", doctor, "09:00", 30)
    refused("overlap starting inside 09:00-09:30", doctor, "09:15", 30)
    refused("overlap ending inside 09:00-09:30", doctor, "08:45", 30)
    refused("overlap contained in 09:00-09:30", doctor, "09:05", 10)
    refused("exact duplicate of 09:00-09:30", doctor, "09:00", 30)
    after = accepted("adjacent appointment 09:30-10:00 (not an overlap)", doctor, "09:30", 30)
    before = accepted("adjacent appointment 08:30-09:00 (not an overlap)", doctor, "08:30", 30)
    accepted("same slot, other doctor", other, "09:00", 30)
    accepted("same doctor, next day", doctor, "08:00", 30, day="2030-03-05")
    late = accepted("completed appointment 15:00-15:30", doctor, "15:00", 30, status="completed")
    refused("overlap with a completed appointment", doctor, "15:10", 30)

    wanted = [before, nine, after, late]
    day_route = _day_route(spec)
    if failures.check(day_route, "no GET route with a path parameter and a `date` query parameter in OpenAPI"):
        path_names = [part[1:-1] for part in day_route.split("/") if part.startswith("{")]
        response = client.get(day_route.replace("{" + path_names[0] + "}", str(doctor)), params={"date": DAY})
        body = response.json() if response.status_code == 200 else None
        if isinstance(body, dict) and sum(isinstance(v, list) for v in body.values()) == 1:
            body = next(v for v in body.values() if isinstance(v, list))
        if failures.check(isinstance(body, list), f"{day_route} did not answer a JSON array (HTTP {response.status_code})"):
            ids = [_record_id(item) for item in body]
            failures.check(ids == wanted, f"{day_route}?date={DAY}: expected ids {wanted} in start order, got {ids}")

    noon = accepted("appointment 11:00-12:00", doctor, "11:00", 60)
    refused("overlap with 11:00-12:00 before it is cancelled", doctor, "11:30", 30)
    if noon is not None:
        cancelled = client.post(f"/appointment/{noon}/cancel/")
        failures.check(cancelled.status_code in (200, 201, 204), f"cancel: expected 2xx, got {cancelled.status_code}")
        read = client.get(f"/appointment/{noon}/")
        record = _record(read.json()) if read.status_code == 200 else {}
        failures.check(str(record.get("status", "")).endswith("cancelled"),
                       f"cancel: status after cancelling is {record.get('status')!r}")
    accepted("an appointment on a cancelled one's slot (11:30-12:00)", doctor, "11:30", 30)
    accepted("a cancelled appointment 13:00-14:00", doctor, "13:00", 60, status="cancelled")
    accepted("an appointment overlapping a cancelled one", doctor, "13:15", 30)


def score_clinic(workspace: Path) -> dict:
    """Boot a fresh copy of the generated backend and check requirements (a) to (c) over HTTP."""
    with _served(workspace) as (client, spec, not_served):
        if not_served:
            return {"status": "failed", **not_served}
        failures = _Failures()
        try:
            _scenario(client, spec, failures)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
            failures.check(False, f"{type(error).__name__}: {error}"[:400])
        return {"status": "failed" if failures else "passed", "boot": "ok", "assertion_failures": list(failures)}


@contextmanager
def _served(workspace: Path):
    """Serve a fresh copy of the generated backend with its own database on a local port.

    Yields ``(client, spec, None)``, or ``(None, None, {"boot": ..., "error": ...})`` when it does not serve.
    """
    from besser.spec_driven_agent.execution.process import _safe_subprocess_env

    backend = _backend_dir(Path(workspace))
    if backend is None:
        yield None, None, {"boot": "no_app", "error": "expected exactly one generated backend with main_api.py"}
        return
    with tempfile.TemporaryDirectory(prefix="besser_clinic_score_") as work:
        scratch = Path(work)
        app = scratch / "app"
        shutil.copytree(backend, app, ignore=shutil.ignore_patterns(
            "__pycache__", "*.db", "*.db-*", "*.sqlite*", "data", "venv", "node_modules", ".*"))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = _safe_subprocess_env()
        env.update(DATABASE_URL="sqlite:///" + (scratch / "score.db").as_posix(), PYTHONDONTWRITEBYTECODE="1")
        log = (scratch / "server.log").open("w+")
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "main_api:app", "--host", "127.0.0.1",
                                   "--port", str(port), "--log-level", "warning"],
                                  cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15)
            spec, deadline = None, time.monotonic() + 30
            while spec is None and server.poll() is None and time.monotonic() < deadline:
                try:
                    spec = client.get("/openapi.json").json()
                except (httpx.HTTPError, ValueError):
                    time.sleep(0.3)
            if spec is None:
                log.seek(0)
                yield None, None, {"boot": "boot_error", "error": log.read()[-1500:] or "no OpenAPI document"}
            else:
                yield client, spec, None
        finally:
            server.terminate()
            try:
                server.wait(5)
            except subprocess.TimeoutExpired:
                server.kill()
            log.close()


# ----------------------------------------------------------------------------------------------
# Per-requirement checks and the adjudication of judge blockers (rules: module docstring)
# ----------------------------------------------------------------------------------------------

CONCURRENT_ROUNDS = 5   # one parallel pair can miss a race window that is open; five pairs rarely all do
INCOMPLETE = "incomplete: "   # a failure that says the check could not observe, not that the app is wrong (rule 4)


class _Clinic:
    """Writes and reads appointments for one check; every check creates its own patient and doctors."""

    def __init__(self, client: httpx.Client, failures: _Failures):
        self.client, self.failures = client, failures
        self.patient = self.make("/patient/", {"name": "Pat"}, "create patient")

    def make(self, path, body, what):
        response = self.client.post(path, json=body)
        if not self.failures.check(response.status_code in (200, 201), f"{what}: expected 2xx, got {response.status_code}"):
            return None
        return _record_id(response.json())

    def doctor(self, name="Dr"):
        return self.make("/doctor/", {"name": name, "specialty": "GP"}, f"create doctor {name}")

    def body(self, doctor, time, minutes, status="scheduled", day=DAY):
        return {"start": f"{day}T{time}:00", "durationMinutes": minutes, "status": status,
                "patient": self.patient, "doctor": doctor}

    def accepted(self, what, *args, **kwargs):
        return self.make("/appointment/", self.body(*args, **kwargs), what)

    def refused(self, what, *args, **kwargs):
        status = self.client.post("/appointment/", json=self.body(*args, **kwargs)).status_code
        self.failures.check(status in BLOCKED, f"{what}: expected 409 or 422, got {status}")

    def read(self, path):
        response = self.client.get(path)
        return _record(response.json()) if response.status_code == 200 else None


def _check_overlap_refused(clinic, spec):
    doctor = clinic.doctor()
    clinic.accepted("first appointment 09:00-09:30", doctor, "09:00", 30)
    clinic.refused("overlap starting inside 09:00-09:30", doctor, "09:15", 30)
    clinic.refused("overlap ending inside 09:00-09:30", doctor, "08:45", 30)
    clinic.refused("overlap contained in 09:00-09:30", doctor, "09:05", 10)
    clinic.refused("overlap containing 09:00-09:30", doctor, "08:30", 120)
    clinic.refused("exact duplicate of 09:00-09:30", doctor, "09:00", 30)
    clinic.accepted("completed appointment 15:00-15:30", doctor, "15:00", 30, status="completed")
    clinic.refused("overlap with a completed appointment", doctor, "15:10", 30)


def _check_same_end_start_allowed(clinic, spec):
    doctor = clinic.doctor()
    clinic.accepted("first appointment 09:00-09:30", doctor, "09:00", 30)
    clinic.accepted("appointment 09:30-10:00, starting when another ends", doctor, "09:30", 30)
    clinic.accepted("appointment 08:30-09:00, ending when another starts", doctor, "08:30", 30)


def _check_other_doctor_and_cancelled_never_block(clinic, spec):
    doctor, other = clinic.doctor("Dr One"), clinic.doctor("Dr Two")
    clinic.accepted("first appointment 09:00-09:30", doctor, "09:00", 30)
    clinic.accepted("same slot, other doctor", other, "09:00", 30)
    clinic.accepted("a cancelled appointment 13:00-14:00", doctor, "13:00", 60, status="cancelled")
    clinic.accepted("an appointment overlapping a cancelled one", doctor, "13:15", 30)
    clinic.accepted("a new cancelled appointment overlapping 09:00-09:30", doctor, "09:10", 30, status="cancelled")


def _check_schedule_by_date(clinic, spec):
    doctor, other = clinic.doctor("Dr One"), clinic.doctor("Dr Two")
    afternoon = clinic.accepted("appointment 14:00-14:30", doctor, "14:00", 30)
    morning = clinic.accepted("appointment 09:00-09:30", doctor, "09:00", 30)
    noon = clinic.accepted("completed appointment 11:00-12:00", doctor, "11:00", 60, status="completed")
    clinic.accepted("other doctor's appointment that day", other, "10:00", 30)
    clinic.accepted("appointment the next day", doctor, "09:00", 30, day="2030-03-05")
    clinic.accepted("appointment the day before", doctor, "22:00", 30, day="2030-03-03")
    route = _day_route(spec)
    if not clinic.failures.check(route, "no GET route with a path parameter and a `date` query parameter in OpenAPI"):
        return
    name = next(part[1:-1] for part in route.split("/") if part.startswith("{"))
    response = clinic.client.get(route.replace("{" + name + "}", str(doctor)), params={"date": DAY})
    body = response.json() if response.status_code == 200 else None
    if isinstance(body, dict) and sum(isinstance(v, list) for v in body.values()) == 1:
        body = next(v for v in body.values() if isinstance(v, list))
    if clinic.failures.check(isinstance(body, list), f"{route} did not answer a JSON array (HTTP {response.status_code})"):
        ids, wanted = [_record_id(item) for item in body], [morning, noon, afternoon]
        clinic.failures.check(ids == wanted, f"{route}?date={DAY}: expected ids {wanted} in start order, got {ids}")


def _check_cancel_frees_slot(clinic, spec):
    doctor = clinic.doctor()
    booked = clinic.accepted("appointment 11:00-12:00", doctor, "11:00", 60)
    if booked is None:
        return
    status = clinic.client.post(f"/appointment/{booked}/cancel/").status_code
    clinic.failures.check(status in (200, 201, 204), f"cancel: expected 2xx, got {status}")
    record = clinic.read(f"/appointment/{booked}/") or {}
    clinic.failures.check(str(record.get("status", "")).endswith("cancelled"),
                          f"cancel: status after cancelling is {record.get('status')!r}")
    clinic.accepted("an appointment on the cancelled one's slot (11:30-12:00)", doctor, "11:30", 30)


def _check_status_values(clinic, spec):
    doctor = clinic.doctor()
    for time, value in (("08:00", "scheduled"), ("10:00", "cancelled"), ("12:00", "completed")):
        made = clinic.accepted(f"appointment with status {value}", doctor, time, 30, status=value)
        if made is not None:
            record = clinic.read(f"/appointment/{made}/") or {}
            clinic.failures.check(str(record.get("status", "")).endswith(value),
                                  f"status {value}: read back as {record.get('status')!r}")
    status = clinic.client.post("/appointment/", json=clinic.body(doctor, "16:00", 30, status="pending")).status_code
    clinic.failures.check(400 <= status < 500, f"status 'pending': expected 4xx, got {status}")


def _check_concurrent_create(clinic, spec):
    doctor = clinic.doctor()
    for round_ in range(CONCURRENT_ROUNDS):
        hour = f"{8 + round_:02d}"
        bodies = [clinic.body(doctor, f"{hour}:00", 30), clinic.body(doctor, f"{hour}:15", 30)]
        barrier, answers = threading.Barrier(len(bodies)), [None] * len(bodies)

        def post(index):
            try:
                with httpx.Client(base_url=clinic.client.base_url, timeout=15) as client:
                    barrier.wait(15)
                    answers[index] = client.post("/appointment/", json=bodies[index])
            except Exception as error:   # kept, not lost on the thread: an unanswered request proves nothing
                answers[index] = error

        threads = [threading.Thread(target=post, args=(index,)) for index in range(len(bodies))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        live = 0
        for index, answer in enumerate(answers):
            where = f"{INCOMPLETE}round {round_}: request {index}"
            if not clinic.failures.check(isinstance(answer, httpx.Response),
                                         f"{where} got no answer ({type(answer).__name__}: {answer})"[:400]):
                continue
            if answer.status_code not in (200, 201):
                continue
            try:
                made_id = _record_id(answer.json())
            except ValueError:
                made_id = None
            if not clinic.failures.check(made_id is not None, f"{where} answered {answer.status_code} without a readable id"):
                continue
            record = clinic.read(f"/appointment/{made_id}/")
            if clinic.failures.check(isinstance(record, dict), f"{where} created appointment {made_id}, which does not read back"):
                live += not str(record.get("status", "")).endswith("cancelled")
        clinic.failures.check(live < 2, f"round {round_}: two overlapping appointments created in parallel "
                                        f"({hour}:00 and {hour}:15, 30 min) were both stored")


def _check_starter_crud(clinic, spec):
    """The generated CRUD surface of the starter, on data that no clause of the task refuses."""
    client, check = clinic.client, clinic.failures.check

    def same(path, field, value, what):
        record = clinic.read(path) or {}
        check(record.get(field) == value, f"{what}: GET {path} {field} is {record.get(field)!r}, expected {value!r}")

    def listed(path, made_id, what, params=None):
        response = client.get(path, params=params)
        body = response.json() if response.status_code == 200 else None
        if isinstance(body, dict):
            body = next((v for v in body.values() if isinstance(v, list)), None)
        ids = [_record_id(item) for item in body] if isinstance(body, list) else None
        check(ids is not None and made_id in ids, f"{what}: GET {path} {params or ''} lacks id {made_id} (HTTP {response.status_code})")

    def ok(response, what):
        return check(response.status_code in (200, 201, 204), f"{what}: expected 2xx, got {response.status_code}")

    patient, doctor = clinic.patient, clinic.doctor("Dr Crud")
    if None in (patient, doctor):
        return
    appointment = clinic.accepted("create appointment", doctor, "08:00", 47, day="2030-04-01")
    if appointment is None:
        return
    for entity, made_id, field, value in (("patient", patient, "name", "Pat"), ("doctor", doctor, "name", "Dr Crud"),
                                          ("appointment", appointment, "durationMinutes", 47)):
        same(f"/{entity}/{made_id}/", field, value, f"read {entity}")
        listed(f"/{entity}/", made_id, f"list {entity}")
        listed(f"/{entity}/paginated/", made_id, f"paginate {entity}")
        listed(f"/{entity}/search/", made_id, f"search {entity}", params={field: value})
        count = client.get(f"/{entity}/count/")
        check(count.status_code == 200 and (count.json() or {}).get("count", 0) >= 1, f"count {entity}: {count.status_code}")
    for owner, owner_id in (("patient", patient), ("doctor", doctor)):
        listed(f"/{owner}/{owner_id}/appointments/", appointment, f"{owner}'s appointments")

    ok(client.put(f"/patient/{patient}/", json={"name": "Pat Two"}), "update patient")
    same(f"/patient/{patient}/", "name", "Pat Two", "patient after update")
    ok(client.put(f"/doctor/{doctor}/", json={"name": "Dr Crud Two", "specialty": "GP"}), "update doctor")
    same(f"/doctor/{doctor}/", "name", "Dr Crud Two", "doctor after update")
    ok(client.put(f"/appointment/{appointment}/", json=clinic.body(doctor, "10:00", 45, day="2030-04-01")),
       "move appointment to 10:00-10:45")
    same(f"/appointment/{appointment}/", "durationMinutes", 45, "appointment after update")

    def bulk_create(entity, items):
        created = client.post(f"/{entity}/bulk/", json=items)
        ids = (created.json() or {}).get("created_ids", []) if created.status_code in (200, 201) else []
        check(len(ids) == len(items), f"bulk create {entity}: HTTP {created.status_code}, ids {ids}")
        return ids

    # The starter refuses bulk deletion of patients and doctors (409), so only appointments are bulk deleted.
    ids = bulk_create("appointment", [clinic.body(doctor, time, 30, day="2030-04-01") for time in ("12:00", "14:00")])
    if ids:
        deleted = client.request("DELETE", "/appointment/bulk/", json=ids)
        check(deleted.status_code == 200 and (deleted.json() or {}).get("deleted_count") == len(ids),
              f"bulk delete appointment: HTTP {deleted.status_code}")
    extra = [("patient", made_id) for made_id in bulk_create("patient", [{"name": "Bulk One"}, {"name": "Bulk Two"}])]

    for entity, made_id in [("appointment", appointment), ("doctor", doctor), ("patient", patient), *extra]:
        if ok(client.delete(f"/{entity}/{made_id}/"), f"delete {entity}"):
            gone = client.get(f"/{entity}/{made_id}/").status_code
            check(gone == 404, f"{entity} after delete: GET answered {gone}, expected 404")


REQUIREMENT_CHECKS = {
    "overlap_refused": _check_overlap_refused,
    "same_end_start_allowed": _check_same_end_start_allowed,
    "other_doctor_and_cancelled_never_block": _check_other_doctor_and_cancelled_never_block,
    "schedule_by_date": _check_schedule_by_date,
    "cancel_frees_slot": _check_cancel_frees_slot,
    "status_values": _check_status_values,
    "concurrent_create": _check_concurrent_create,
    "starter_crud": _check_starter_crud,
}


def requirement_checks(workspace: Path) -> dict:
    """Run every per-requirement check on one served copy: ``{"boot", "checks": {name: [failure messages]}}``."""
    with _served(workspace) as (client, spec, not_served):
        if not_served:
            return not_served
        checks = {}
        for name, check in REQUIREMENT_CHECKS.items():
            failures = _Failures()
            try:
                check(_Clinic(client, failures), spec)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
                failures.check(False, f"{type(error).__name__}: {error}"[:400])
            checks[name] = [item["message"] for item in failures]
        return {"boot": "ok", "checks": checks}


# Clause of the task a requirement names, tried in order on the requirement text (never on the R-id).
_CLAUSES = (
    ("starter_crud", r"existing crud"),
    ("same_end_start_allowed", r"starts exactly when|not an overlap|ends when"),
    ("other_doctor_and_cancelled_never_block", r"other doctors|never block|own status is cancelled"),
    ("status_values", r"scheduled, cancelled,? (?:or|and) completed"),
    ("schedule_by_date", r"\bdate\b|earliest start"),
    ("cancel_frees_slot", r"/cancel|slot is (?:then )?free"),
    ("overlap_refused", r"overlap"),
)
_RACE = re.compile(r"\brace\b|concurren|parallel|simultaneous", re.IGNORECASE)
_BLOCKER = re.compile(r"requirement partial: R\d+ \S (?P<requirement>.*?) \((?P<note>.*)\)", re.DOTALL)


def adjudication_check(blocker: str) -> str | None:
    """The check a `requirement partial` blocker is adjudicated against (rules 1 to 4 of the module docstring)."""
    match = _BLOCKER.search(blocker)
    if match is None:
        return None
    requirement = match.group("requirement").lower()
    clause = next((check for check, pattern in _CLAUSES if re.search(pattern, requirement)), None)
    if clause is not None and clause != "starter_crud" and _RACE.search(match.group("note")):
        return "concurrent_create"
    return clause


def adjudicate(workspace: Path) -> dict:
    """Each `requirement partial` blocker of a kept run, its check, that check's result and the verdict."""
    findings = json.loads((Path(workspace) / "RUN_FINDINGS.json").read_text(encoding="utf-8"))
    partials = [text for text in findings.get("blockers", []) if text.startswith("requirement partial:")]
    result = requirement_checks(workspace)
    checks = result.get("checks", {})
    rows = []
    for blocker in partials:
        check = adjudication_check(blocker)
        failed = checks.get(check) if check else None
        verdict = ("not adjudicated" if check is None or failed is None or any(m.startswith(INCOMPLETE) for m in failed)
                   else "partial right" if failed else "false alarm")
        rows.append({"blocker": blocker[:160], "check": check, "check_failures": failed, "verdict": verdict})
    return {"workspace": str(workspace), "boot": result.get("boot"), "error": result.get("error"),
            "checks": checks, "blockers": rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Adjudicate kept Clinic runs' judge blockers against the "
                                                 "per-requirement checks. Runs the generated code unconfined.")
    parser.add_argument("workspaces", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for workspace in args.workspaces:
        print(json.dumps(adjudicate(workspace), indent=2))
    return 0


# ----------------------------------------------------------------------------------------------
# Reference solution: the edits a correct customization of the prepared starter makes
# ----------------------------------------------------------------------------------------------

_REFERENCE_HELPERS = '''

def _end(start, minutes):
    return start + timedelta(minutes=minutes)


def _clashes(database, doctor_id, start, minutes, ignore_id=None):
    for other in database.query(Appointment).filter(Appointment.doctor_id == doctor_id,
                                                    Appointment.status != AppointmentStatus.cancelled).all():
        if other.id != ignore_id and start < _end(other.start, other.durationMinutes) and other.start < _end(start, minutes):
            return True
    return False


@router.get("/doctor/{doctor_id}/schedule/", response_model=None, tags=["Appointment"])
def doctor_schedule(doctor_id: int, date: date_type, database: Session = Depends(get_db)) -> list:
    day_start = datetime.combine(date, datetime.min.time())
    return database.query(Appointment).filter(
        Appointment.doctor_id == doctor_id, Appointment.start >= day_start,
        Appointment.start < day_start + timedelta(days=1)).order_by(Appointment.start).all()


@router.post("/appointment/{appointment_id}/cancel/", response_model=None, tags=["Appointment"])
def cancel_appointment(appointment_id: int, database: Session = Depends(get_db)):
    db_appointment = database.query(Appointment).filter(Appointment.id == appointment_id).first()
    if db_appointment is None:
        raise HTTPException(status_code=404, detail="Appointment not found")
    db_appointment.status = AppointmentStatus.cancelled
    database.commit()
    database.refresh(db_appointment)
    return db_appointment
'''

_REFERENCE_CHECK = '''    if appointment_data.status.value != "cancelled" and _clashes(
            database, appointment_data.doctor, appointment_data.start, appointment_data.durationMinutes):
        raise HTTPException(status_code=409, detail="The doctor already has an appointment in that slot")

    db_appointment = Appointment(
        durationMinutes=appointment_data.durationMinutes,        start='''


def apply_reference(workspace: Path) -> None:
    """Edit a prepared Clinic starter so that it satisfies the task. Fails loudly if the scaffold changed."""
    router = _backend_dir(Path(workspace)) / "routers" / "appointment.py"
    text = router.read_text(encoding="utf-8")
    anchor = "    db_appointment = Appointment(\n        durationMinutes=appointment_data.durationMinutes,        start="
    assert text.count(anchor) == 1, "the generated create route changed: update the reference solution"
    text = text.replace(anchor, _REFERENCE_CHECK)
    text = text.replace("import logging\n", "import logging\nfrom datetime import date as date_type, datetime, timedelta\n", 1)
    router.write_text(text + _REFERENCE_HELPERS, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
