"""The comparison tasks' scorers are calibrated: the untouched starter fails, a reference solution passes."""
import http.server
import json
import socket
import threading
from contextlib import contextmanager

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")
pytest.importorskip("uvicorn")

import httpx  # noqa: E402

from tests.spec_driven_agent import shelf_app  # noqa: E402
from tests.spec_driven_agent.scripts import benchmark_clinic as clinic  # noqa: E402
from tests.spec_driven_agent.scripts import benchmark_shelf as bench  # noqa: E402
from tests.spec_driven_agent.scripts.benchmark_clinic import (  # noqa: E402
    REQUIREMENT_CHECKS, adjudication_check, apply_reference, requirement_checks,
)

pytestmark = pytest.mark.slow   # each scorer boots a generated backend in a subprocess


def starter(tmp_path, task):
    workspace = tmp_path / task
    assert bench.main(["--prepare", str(workspace), "--task", task]) == 0
    assert (workspace / "TASK.md").read_text(encoding="utf-8") == bench.BENCH_TASKS[task].text
    return workspace


def score(workspace, task):
    result = bench.BENCH_TASKS[task].score(workspace)
    if result.get("boot") != "ok":   # no sandbox, no uvicorn, no free port: the runtime is not here
        pytest.skip(f"the generated backend could not be started here: {result.get('error')}")
    return result


def test_shelf_starter_fails(tmp_path):
    result = score(starter(tmp_path, "shelf"), "shelf")
    assert result["status"] == "failed" and result["assertion_failures"]


def test_shelf_reference_passes(tmp_path):
    workspace = starter(tmp_path, "shelf")
    shelf_app.apply_reference(workspace)
    result = score(workspace, "shelf")
    assert result["status"] == "passed", result["assertion_failures"]
    assert result["assertion_failures"] == []


def test_shelf_scorer_catches_omitted_empty_library(tmp_path):
    """Leaving the empty library out of both per-library maps must fail, and only on that field."""
    workspace = starter(tmp_path, "shelf")
    shelf_app.apply_omitting_empty_libraries(workspace)
    result = score(workspace, "shelf")
    assert result["status"] == "failed"
    paths = {item["index"]: item["message"] for item in result["assertion_failures"]}
    # Requests 6 and 7 are /shelf/stats/ and /shelf/totals/; the book total and Central's sum stay right.
    assert sorted(paths) == [6, 7], result["assertion_failures"]
    assert all("Harbor" in message for message in paths.values()), result["assertion_failures"]


def test_clinic_starter_fails_and_reference_passes(tmp_path):
    workspace = starter(tmp_path, "clinic")
    before = score(workspace, "clinic")
    assert before["status"] == "failed"
    messages = " | ".join(item["message"] for item in before["assertion_failures"])
    # The three requirements each fail on their own, not through a boot problem.
    assert "overlap starting inside" in messages and "`date` query parameter" in messages and "cancel:" in messages
    # What the starter already does right is not reported: adjacent and cancelled-slot appointments are accepted.
    assert "adjacent" not in messages and "on a cancelled one" not in messages

    apply_reference(workspace)
    after = score(workspace, "clinic")
    assert after["status"] == "passed", after["assertion_failures"]
    assert after["assertion_failures"] == []


def apply_wrong_overlap(workspace):
    """The reference with an overlap test that counts touching appointments (`<=`) as overlapping."""
    apply_reference(workspace)
    router = workspace / "backend" / "routers" / "appointment.py"
    text = router.read_text(encoding="utf-8")
    broken = text.replace("start < _end(other.start, other.durationMinutes) and other.start < _end(start, minutes)",
                          "start <= _end(other.start, other.durationMinutes) and other.start <= _end(start, minutes)")
    assert broken != text
    router.write_text(broken, encoding="utf-8")


def test_clinic_scorer_catches_partial_solutions(tmp_path):
    """An overlap rule that also blocks adjacent or cancelled slots must fail, not pass."""
    workspace = starter(tmp_path, "clinic")
    apply_wrong_overlap(workspace)
    result = score(workspace, "clinic")
    assert result["status"] == "failed"
    assert any("adjacent" in item["message"] for item in result["assertion_failures"])


# ----------------------------------------------------------------------------------------------
# Per-requirement checks: the oracle the live judge blockers are adjudicated against (S04)
# ----------------------------------------------------------------------------------------------

def failing_checks(workspace):
    result = requirement_checks(workspace)
    if result.get("boot") != "ok":
        pytest.skip(f"the generated backend could not be started here: {result.get('error')}")
    assert list(result["checks"]) == list(REQUIREMENT_CHECKS)
    return {name: messages for name, messages in result["checks"].items() if messages}


def test_clinic_reference_passes_every_requirement_check(tmp_path):
    workspace = starter(tmp_path, "clinic")
    apply_reference(workspace)
    assert failing_checks(workspace) == {}


def test_clinic_starter_keeps_crud_and_fails_the_feature_checks(tmp_path):
    """The starter is the CRUD oracle's own ground truth; it lacks (a)'s refusal, (b) and (c).

    The permissive sub-rules (touching slots, other doctors, cancelled appointments) and the status
    values hold on the starter already: it refuses nothing and stores the enum the model declares.
    """
    failing = failing_checks(starter(tmp_path, "clinic"))
    assert sorted(failing) == ["cancel_frees_slot", "concurrent_create", "overlap_refused", "schedule_by_date"], failing


def test_clinic_wrong_overlap_fails_exactly_the_touching_slot_check(tmp_path):
    workspace = starter(tmp_path, "clinic")
    apply_wrong_overlap(workspace)
    failing = failing_checks(workspace)
    assert sorted(failing) == ["same_end_start_allowed"], failing


# The four adjudicable blockers of the kept workspaces, as RUN_FINDINGS.json records them (judge notes shortened).
KEPT_BLOCKERS = {
    "status_values": "requirement partial: R12 — The appointment status is one of scheduled, cancelled or "
                     "completed. (The enum has the three values, but create_appointment stores "
                     "status=appointment_data.status.name ... leaning implemented); inspect and complete",
    "starter_crud": "requirement partial: R15 — The existing CRUD API and model must keep working as they do now. "
                    "(Existing CRUD appears intact. ... the update path bypasses the overlap check on attach-only "
                    "moves is not a CRUD regression.); inspect and complete the missing behaviour",
    "concurrent_create": "requirement partial: R1 — Creating an appointment must be refused with HTTP 409 or 422 "
                         "when it overlaps another non-cancelled appointment of the same doctor. (create_appointment "
                         "calls assert_no_overlap ... race conditions are not guarded.); inspect and complete",
}


@pytest.mark.parametrize("check", sorted(KEPT_BLOCKERS))
def test_adjudication_maps_a_blocker_to_its_check_by_requirement_text(check):
    assert adjudication_check(KEPT_BLOCKERS[check]) == check


def test_adjudication_maps_each_clause_of_the_task():
    def blocker(requirement, note="partial"):
        return f"requirement partial: R7 — {requirement} ({note}); inspect and complete the missing behaviour"

    assert adjudication_check(blocker("Creating an appointment must be refused when it overlaps another "
                                      "non-cancelled appointment of the same doctor.")) == "overlap_refused"
    assert adjudication_check(blocker("An appointment that starts exactly when another ends is not an overlap."
                                      )) == "same_end_start_allowed"
    assert adjudication_check(blocker("Other doctors' appointments and cancelled appointments never block."
                                      )) == "other_doctor_and_cancelled_never_block"
    assert adjudication_check(blocker("A GET endpoint returns the doctor's appointments on the day given by the "
                                      "`date` query parameter, earliest start first.")) == "schedule_by_date"
    assert adjudication_check(blocker("POST /appointment/{id}/cancel/ sets the status to cancelled; the slot is "
                                      "then free.")) == "cancel_frees_slot"
    assert adjudication_check(blocker("Verify the behavior by exercising the API.")) is None


# ----------------------------------------------------------------------------------------------
# concurrent_create must not pass on requests it never saw answered (S04 review)
# ----------------------------------------------------------------------------------------------

def concurrent_failures(client):
    failures = clinic._Failures()
    clinic._check_concurrent_create(clinic._Clinic(client, failures), {})
    return [item["message"] for item in failures]


def test_concurrent_create_fails_incomplete_when_the_parallel_requests_get_no_answer():
    """Nothing listens on the port: both threaded POSTs raise ConnectError. Before the fix the check passed."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = probe.getsockname()[1]

    class Unreachable:
        base_url = httpx.URL(f"http://127.0.0.1:{closed}")

        def post(self, path, json=None):   # the check's own setup (patient, doctor) on the main client
            return httpx.Response(201, json={"id": 1})

        def get(self, path, params=None):
            return httpx.Response(404)

    messages = concurrent_failures(Unreachable())
    assert len(messages) == 2 * clinic.CONCURRENT_ROUNDS, messages
    assert all(m.startswith(clinic.INCOMPLETE) and "got no answer (ConnectError" in m for m in messages), messages


@contextmanager
def tiny_server(appointment_body):
    """Answers POST /appointment/ with 201 and the given body, other POSTs with an id, every GET with 404."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.reply(201, appointment_body if self.path == "/appointment/" else {"id": 1})

        def do_GET(self):
            self.reply(404, {"detail": "Not Found"})

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_address[1]}", timeout=5) as client:
            yield client
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("body, expected", [({"ok": True}, "without a readable id"), ({"id": 7}, "does not read back")])
def test_concurrent_create_fails_incomplete_when_a_created_appointment_cannot_be_read(body, expected):
    with tiny_server(body) as client:
        messages = concurrent_failures(client)
    assert len(messages) == 2 * clinic.CONCURRENT_ROUNDS, messages
    assert all(m.startswith(clinic.INCOMPLETE) and expected in m for m in messages), messages


@pytest.mark.parametrize("messages, verdict", [
    ([clinic.INCOMPLETE + "round 0: request 1 got no answer (ConnectError: refused)"], "not adjudicated"),
    (["round 0: two overlapping appointments created in parallel were both stored"], "partial right"),
    ([], "false alarm"),
])
def test_adjudicate_does_not_count_an_incomplete_concurrent_run(tmp_path, monkeypatch, messages, verdict):
    (tmp_path / "RUN_FINDINGS.json").write_text(json.dumps({"blockers": [KEPT_BLOCKERS["concurrent_create"]]}))
    monkeypatch.setattr(clinic, "requirement_checks",
                        lambda workspace: {"boot": "ok", "checks": {"concurrent_create": messages}})
    [row] = clinic.adjudicate(tmp_path)["blockers"]
    assert (row["check"], row["verdict"]) == ("concurrent_create", verdict)
