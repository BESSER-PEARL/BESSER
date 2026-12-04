"""The Clinic comparison task: model, task text, execution-based scorer and a reference solution.

The scorer boots the generated backend from a fresh copy with its own database on a local port,
writes and reads real data over HTTP, and finds the routes the task leaves open in the app's own
OpenAPI document. It runs the generated code in a plain subprocess with a scrubbed environment: it is
not confined, unlike the Shelf scorer (``probe_api_scenario``), which uses the Linux sandbox where one exists.
"""

import shutil
import socket
import subprocess
import sys
import tempfile
import time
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
    from besser.spec_driven_agent.execution.process import _safe_subprocess_env

    backend = _backend_dir(Path(workspace))
    if backend is None:
        return {"status": "failed", "boot": "no_app", "error": "expected exactly one generated backend with main_api.py"}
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
                return {"status": "failed", "boot": "boot_error", "error": log.read()[-1500:] or "no OpenAPI document"}
            failures = _Failures()
            try:
                _scenario(client, spec, failures)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
                failures.check(False, f"{type(error).__name__}: {error}"[:400])
            return {"status": "failed" if failures else "passed", "boot": "ok", "assertion_failures": list(failures)}
        finally:
            server.terminate()
            try:
                server.wait(5)
            except subprocess.TimeoutExpired:
                server.kill()
            log.close()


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

_REFERENCE_CHECK = '''    if appointment_data.status != AppointmentStatus.cancelled and _clashes(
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
