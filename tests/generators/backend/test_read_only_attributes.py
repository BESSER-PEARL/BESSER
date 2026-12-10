"""A read-only attribute is the server's to set: request bodies do not carry it and a sent value is ignored.

``Property(is_read_only=True)`` is OpenAPI's ``readOnly``: a booking's status, an owner id. A default alone
fills an omitted value but takes a sent one, so "created as PENDING whatever the client sends" could not be
said in the model.
"""
import json
import subprocess
import sys
import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    Class, Constraint, DomainModel, Enumeration, EnumerationLiteral, IntegerType, Property, StringType,
)
from besser.generators.backend import BackendGenerator

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

CLIENT_SCRIPT = textwrap.dedent("""
    import json
    import main_api
    from fastapi.testclient import TestClient

    with TestClient(main_api.app) as client:
        sent = client.post("/booking/", json={"guest": "A", "status": "CONFIRMED", "code": "X", "nights": -5})
        omitted = client.post("/booking/", json={"guest": "B"})
        updated = client.put("/booking/1/", json={"guest": "A2", "status": "CONFIRMED"})
        print(json.dumps({
            "sent": [sent.status_code, sent.json()],
            "omitted": [omitted.status_code, omitted.json()],
            "updated": [updated.status_code, updated.json()],
            "read": client.get("/booking/1/").json(),
        }))
""")


def _model(constraints=()):
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="PENDING"),
                                                 EnumerationLiteral(name="CONFIRMED")})
    booking = Class(name="Booking", attributes={
        Property(name="guest", type=StringType),
        Property(name="status", type=status, default_value="PENDING", is_read_only=True),
        Property(name="code", type=StringType, is_read_only=True),  # no default: the server's to fill
        Property(name="nights", type=IntegerType, default_value=1, is_read_only=True),
    })
    model = DomainModel(name="Hotel", types={booking, status})
    model.constraints = {Constraint(name=name, context=booking, expression=expression, language="OCL")
                         for name, expression in constraints}
    return model


def _record(answer):
    """The object of a create, update or read answer, wrapped (``{"booking": {...}}``) or bare."""
    return answer.get("booking", answer)


def test_request_schemas_leave_it_out(tmp_path):
    BackendGenerator(model=_model(), output_dir=str(tmp_path)).generate()

    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    create = schemas[schemas.index("class BookingCreate("):].split("\nclass ")[0]
    assert "guest: str" in create
    assert not any(name in create for name in ("status", "code", "nights"))


def test_a_sent_value_is_ignored_and_the_default_fills_it(tmp_path):
    BackendGenerator(model=_model(), output_dir=str(tmp_path)).generate()

    run = subprocess.run([sys.executable, "-c", CLIENT_SCRIPT], cwd=str(tmp_path),
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    answers = json.loads(run.stdout.strip().splitlines()[-1])

    for name in ("sent", "omitted", "updated"):
        status, body = answers[name]
        assert status == 200, (name, body)
        record = _record(body)
        # The default, whatever was sent; an attribute without one gets its type's empty value.
        assert (record["status"], record["nights"], record["code"]) == ("PENDING", 1, ""), (name, record)
    # It is still read: only writing it is the server's.
    assert _record(answers["read"])["status"] == "PENDING"


def test_a_rule_that_reads_it_is_not_a_validator_of_the_request(tmp_path):
    # Before: the rule became a validator of a field the request schema does not have. The generated
    # module did not import (one attribute), or every POST raised (two attributes).
    model = _model([("nights_positive", "context Booking inv nights_positive: self.nights >= 0"),
                    ("guest_named", "context Booking inv guest_named: self.guest <> ''")])
    BackendGenerator(model=model, output_dir=str(tmp_path)).generate()

    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    code = [line for line in schemas.splitlines() if not line.lstrip().startswith("#")]
    assert not any("field_validator('nights')" in line or "self.nights" in line for line in code)
    assert "it reads 'nights', which the server sets" in schemas
    run = subprocess.run([sys.executable, "-c", CLIENT_SCRIPT], cwd=str(tmp_path),
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr


def test_the_flag_survives_the_editor_json():
    pytest.importorskip("deep_translator")  # the converters import the editor backend's packages
    from besser.utilities.web_modeling_editor.backend.services.converters import (
        class_buml_to_json, process_class_diagram,
    )

    diagram = class_buml_to_json(_model())
    rows = {row["name"]: row for node in diagram["nodes"] for row in node["data"].get("attributes", [])}
    # Written only when set: a file without the key reads as not read-only.
    assert rows["status"]["isReadOnly"] is True and "isReadOnly" not in rows["guest"]

    back = process_class_diagram({"title": "Hotel", "model": diagram})
    booking = next(cls for cls in back.get_classes() if cls.name == "Booking")
    flags = {attribute.name: attribute.is_read_only for attribute in booking.attributes}
    assert flags == {"guest": False, "status": True, "code": True, "nights": True}
