"""Translation of Alloy instances (XML) of the hospital model into B-UML object models.

The instances in ``alloy_instances/hospital`` were generated from ``hospital_model`` with
``AlloySolver.generate_object_models_to_files(scope=3, num_models=30)``: they are the solutions 1, 2 and 6.
Its invariants require every doctor to have more than two appointments: the three of the scope have the same doctor.
``person.id`` is the identifier that BESSER gives to every element, so the ``id`` attribute of the model is read
with ``__getattr__``.
"""
import datetime
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.services.validators.alloy import AlloySolver
from tests.generators.alloy.BUML_hospital_model import hospital_model  # noqa: F401
from tests.utilities.web_modeling_editor.backend.services.validators.alloy.utils_alloy_solver import needs_alloy

# Creating an AlloySolver needs JAVA_HOME and BESSER_ALLOY_JAR
pytestmark = needs_alloy

INSTANCES_DIR = Path(__file__).parent / "alloy_instances" / "hospital"


@pytest.fixture
def object_models(hospital_model, tmp_path):  # noqa: F811
    """The object models of the saved instances, converted with the specification they were generated from."""
    solver = AlloySolver(hospital_model, output_dir=str(tmp_path))
    solver.generate_specification(scope=3)
    xml_files = [str(INSTANCES_DIR / f"instance_{i}.xml") for i in range(3)]
    return solver._instances_to_object_models(xml_files)


def test_one_object_model_per_instance(object_models):
    assert len(object_models) == 3
    assert object_models[0].name == "Object_Diagram_0"
    assert object_models[1].name == "Object_Diagram_1"
    assert object_models[2].name == "Object_Diagram_2"


def test_an_appointment_without_record(object_models):
    object_model = object_models[0]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 7
    assert len(object_model.links) == 9

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    doctor_0 = objects["Doctor_0"]
    patient_0 = objects["Patient_0"]
    appointment_0 = objects["MedicalAppointment_0"]
    appointment_1 = objects["MedicalAppointment_1"]
    appointment_2 = objects["MedicalAppointment_2"]
    record_0 = objects["MedicalRecord_0"]
    record_1 = objects["MedicalRecord_1"]
    assert doctor_0.classifier.name == "Doctor"
    assert patient_0.classifier.name == "Patient"
    assert appointment_0.classifier.name == "MedicalAppointment"
    assert appointment_1.classifier.name == "MedicalAppointment"
    assert appointment_2.classifier.name == "MedicalAppointment"
    assert record_0.classifier.name == "MedicalRecord"
    assert record_1.classifier.name == "MedicalRecord"

    # Doctor attributes
    assert len(doctor_0.slots) == 7
    assert doctor_0.email == "str2"
    assert doctor_0.fullName == "str2"
    assert doctor_0.__getattr__("id") == "str2"
    assert doctor_0.phone == "str0"
    assert doctor_0.consultationFee == 3
    assert doctor_0.medicalLicense == "str0"
    assert doctor_0.specialty == "str1"

    # Patient attributes
    assert len(patient_0.slots) == 7
    assert patient_0.email == "str2"
    assert patient_0.fullName == "str0"
    assert patient_0.__getattr__("id") == "str1"
    assert patient_0.phone == "str0"
    assert patient_0.birthDate == datetime.date(2037, 11, 17)
    assert patient_0.bloodGroup.name == "O_NEGATIVE"
    assert patient_0.patientId == "str0"

    # MedicalAppointment attributes
    assert len(appointment_0.slots) == 4
    assert appointment_0.appointmentDate == datetime.date(2037, 11, 17)
    assert appointment_0.appointmentId == "str1"
    assert appointment_0.reason == "str2"
    assert appointment_0.status.name == "SCHEDULED"

    assert len(appointment_1.slots) == 4
    assert appointment_1.appointmentDate == datetime.date(2033, 12, 31)
    assert appointment_1.appointmentId == "str2"
    assert appointment_1.reason == "str0"
    assert appointment_1.status.name == "CANCELLED"

    assert len(appointment_2.slots) == 4
    assert appointment_2.appointmentDate == datetime.date(2017, 4, 12)
    assert appointment_2.appointmentId == "str1"
    assert appointment_2.reason == "str2"
    assert appointment_2.status.name == "SCHEDULED"

    # MedicalRecord attributes
    assert len(record_0.slots) == 4
    assert record_0.createdDate == datetime.date(2017, 4, 12)
    assert record_0.diagnosis == "str0"
    assert record_0.prescription == "str0"
    assert record_0.recordId == "str2"

    assert len(record_1.slots) == 4
    assert record_1.createdDate == datetime.date(2037, 11, 17)
    assert record_1.diagnosis == "str2"
    assert record_1.prescription == "str2"
    assert record_1.recordId == "str0"

    # MedicalAppointment.record field
    assert appointment_1.record == record_1
    assert appointment_2.record == record_0

    # MedicalRecord.appointment field
    assert record_0.appointment == appointment_2
    assert record_1.appointment == appointment_1

    # Doctor.scheduledAppointments field
    assert len(doctor_0.scheduledAppointments) == 3
    assert appointment_0 in doctor_0.scheduledAppointments
    assert appointment_1 in doctor_0.scheduledAppointments
    assert appointment_2 in doctor_0.scheduledAppointments

    # MedicalAppointment.attendingDoctor field
    assert appointment_0.attendingDoctor == doctor_0
    assert appointment_1.attendingDoctor == doctor_0
    assert appointment_2.attendingDoctor == doctor_0

    # Patient.appointments field
    assert len(patient_0.appointments) == 3
    assert appointment_0 in patient_0.appointments
    assert appointment_1 in patient_0.appointments
    assert appointment_2 in patient_0.appointments

    # MedicalAppointment.patient field
    assert appointment_0.patient == patient_0
    assert appointment_1.patient == patient_0
    assert appointment_2.patient == patient_0

    # Doctor.patients field
    assert doctor_0.patients == patient_0

    # Patient.primaryDoctor field
    assert patient_0.primaryDoctor == doctor_0


def test_two_patients_with_the_same_primary_doctor(object_models):
    object_model = object_models[1]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 9
    assert len(object_model.links) == 11

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    doctor_0 = objects["Doctor_0"]
    patient_0 = objects["Patient_0"]
    patient_1 = objects["Patient_1"]
    appointment_0 = objects["MedicalAppointment_0"]
    appointment_1 = objects["MedicalAppointment_1"]
    appointment_2 = objects["MedicalAppointment_2"]
    record_0 = objects["MedicalRecord_0"]
    record_1 = objects["MedicalRecord_1"]
    record_2 = objects["MedicalRecord_2"]
    assert doctor_0.classifier.name == "Doctor"
    assert patient_0.classifier.name == "Patient"
    assert patient_1.classifier.name == "Patient"
    assert appointment_0.classifier.name == "MedicalAppointment"
    assert appointment_1.classifier.name == "MedicalAppointment"
    assert appointment_2.classifier.name == "MedicalAppointment"
    assert record_0.classifier.name == "MedicalRecord"
    assert record_1.classifier.name == "MedicalRecord"
    assert record_2.classifier.name == "MedicalRecord"

    # Doctor attributes
    assert len(doctor_0.slots) == 7
    assert doctor_0.email == "str2"
    assert doctor_0.fullName == "str2"
    assert doctor_0.__getattr__("id") == "str2"
    assert doctor_0.phone == "str2"
    assert doctor_0.consultationFee == 3
    assert doctor_0.medicalLicense == "str2"
    assert doctor_0.specialty == "str2"

    # Patient attributes
    assert len(patient_0.slots) == 7
    assert patient_0.email == "str2"
    assert patient_0.fullName == "str2"
    assert patient_0.__getattr__("id") == "str1"
    assert patient_0.phone == "str2"
    assert patient_0.birthDate == datetime.date(2037, 11, 17)
    assert patient_0.bloodGroup.name == "O_POSITIVE"
    assert patient_0.patientId == "str2"

    assert len(patient_1.slots) == 7
    assert patient_1.email == "str2"
    assert patient_1.fullName == "str2"
    assert patient_1.__getattr__("id") == "str1"
    assert patient_1.phone == "str2"
    assert patient_1.birthDate == datetime.date(2037, 11, 17)
    assert patient_1.bloodGroup.name == "O_POSITIVE"
    assert patient_1.patientId == "str2"

    # MedicalAppointment attributes
    assert len(appointment_0.slots) == 4
    assert appointment_0.appointmentDate == datetime.date(2037, 11, 17)
    assert appointment_0.appointmentId == "str1"
    assert appointment_0.reason == "str0"
    assert appointment_0.status.name == "SCHEDULED"

    assert len(appointment_1.slots) == 4
    assert appointment_1.appointmentDate == datetime.date(2033, 12, 31)
    assert appointment_1.appointmentId == "str2"
    assert appointment_1.reason == "str2"
    assert appointment_1.status.name == "SCHEDULED"

    assert len(appointment_2.slots) == 4
    assert appointment_2.appointmentDate == datetime.date(2017, 4, 12)
    assert appointment_2.appointmentId == "str1"
    assert appointment_2.reason == "str1"
    assert appointment_2.status.name == "SCHEDULED"

    # MedicalRecord attributes
    assert len(record_0.slots) == 4
    assert record_0.createdDate == datetime.date(2037, 11, 17)
    assert record_0.diagnosis == "str1"
    assert record_0.prescription == "str0"
    assert record_0.recordId == "str1"

    assert len(record_1.slots) == 4
    assert record_1.createdDate == datetime.date(2017, 4, 12)
    assert record_1.diagnosis == "str2"
    assert record_1.prescription == "str1"
    assert record_1.recordId == "str0"

    assert len(record_2.slots) == 4
    assert record_2.createdDate == datetime.date(2033, 12, 31)
    assert record_2.diagnosis == "str2"
    assert record_2.prescription == "str0"
    assert record_2.recordId == "str1"

    # MedicalAppointment.record field
    assert appointment_0.record == record_2
    assert appointment_1.record == record_1
    assert appointment_2.record == record_0

    # MedicalRecord.appointment field
    assert record_0.appointment == appointment_2
    assert record_1.appointment == appointment_1
    assert record_2.appointment == appointment_0

    # Doctor.scheduledAppointments field
    assert len(doctor_0.scheduledAppointments) == 3
    assert appointment_0 in doctor_0.scheduledAppointments
    assert appointment_1 in doctor_0.scheduledAppointments
    assert appointment_2 in doctor_0.scheduledAppointments

    # MedicalAppointment.attendingDoctor field
    assert appointment_0.attendingDoctor == doctor_0
    assert appointment_1.attendingDoctor == doctor_0
    assert appointment_2.attendingDoctor == doctor_0

    # Patient.appointments field
    assert len(patient_0.appointments) == 2
    assert appointment_0 in patient_0.appointments
    assert appointment_2 in patient_0.appointments
    assert patient_1.appointments == appointment_1

    # MedicalAppointment.patient field
    assert appointment_0.patient == patient_0
    assert appointment_1.patient == patient_1
    assert appointment_2.patient == patient_0

    # Doctor.patients field
    assert len(doctor_0.patients) == 2
    assert patient_0 in doctor_0.patients
    assert patient_1 in doctor_0.patients

    # Patient.primaryDoctor field
    assert patient_0.primaryDoctor == doctor_0
    assert patient_1.primaryDoctor == doctor_0


def test_two_patients_without_primary_doctor(object_models):
    object_model = object_models[2]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 9
    assert len(object_model.links) == 9

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    doctor_0 = objects["Doctor_0"]
    patient_0 = objects["Patient_0"]
    patient_1 = objects["Patient_1"]
    appointment_0 = objects["MedicalAppointment_0"]
    appointment_1 = objects["MedicalAppointment_1"]
    appointment_2 = objects["MedicalAppointment_2"]
    record_0 = objects["MedicalRecord_0"]
    record_1 = objects["MedicalRecord_1"]
    record_2 = objects["MedicalRecord_2"]
    assert doctor_0.classifier.name == "Doctor"
    assert patient_0.classifier.name == "Patient"
    assert patient_1.classifier.name == "Patient"
    assert appointment_0.classifier.name == "MedicalAppointment"
    assert appointment_1.classifier.name == "MedicalAppointment"
    assert appointment_2.classifier.name == "MedicalAppointment"
    assert record_0.classifier.name == "MedicalRecord"
    assert record_1.classifier.name == "MedicalRecord"
    assert record_2.classifier.name == "MedicalRecord"

    # Doctor attributes
    assert len(doctor_0.slots) == 7
    assert doctor_0.email == "str2"
    assert doctor_0.fullName == "str2"
    assert doctor_0.__getattr__("id") == "str1"
    assert doctor_0.phone == "str2"
    assert doctor_0.consultationFee == -2
    assert doctor_0.medicalLicense == "str1"
    assert doctor_0.specialty == "str2"

    # Patient attributes
    assert len(patient_0.slots) == 7
    assert patient_0.email == "str2"
    assert patient_0.fullName == "str2"
    assert patient_0.__getattr__("id") == "str0"
    assert patient_0.phone == "str2"
    assert patient_0.birthDate == datetime.date(2037, 11, 17)
    assert patient_0.bloodGroup.name == "O_POSITIVE"
    assert patient_0.patientId == "str2"

    assert len(patient_1.slots) == 7
    assert patient_1.email == "str2"
    assert patient_1.fullName == "str2"
    assert patient_1.__getattr__("id") == "str0"
    assert patient_1.phone == "str2"
    assert patient_1.birthDate == datetime.date(2037, 11, 17)
    assert patient_1.bloodGroup.name == "O_POSITIVE"
    assert patient_1.patientId == "str2"

    # MedicalAppointment attributes
    assert len(appointment_0.slots) == 4
    assert appointment_0.appointmentDate == datetime.date(2037, 11, 17)
    assert appointment_0.appointmentId == "str2"
    assert appointment_0.reason == "str2"
    assert appointment_0.status.name == "SCHEDULED"

    assert len(appointment_1.slots) == 4
    assert appointment_1.appointmentDate == datetime.date(2037, 11, 17)
    assert appointment_1.appointmentId == "str1"
    assert appointment_1.reason == "str1"
    assert appointment_1.status.name == "SCHEDULED"

    assert len(appointment_2.slots) == 4
    assert appointment_2.appointmentDate == datetime.date(2033, 12, 31)
    assert appointment_2.appointmentId == "str2"
    assert appointment_2.reason == "str2"
    assert appointment_2.status.name == "SCHEDULED"

    # MedicalRecord attributes
    assert len(record_0.slots) == 4
    assert record_0.createdDate == datetime.date(2017, 4, 12)
    assert record_0.diagnosis == "str0"
    assert record_0.prescription == "str0"
    assert record_0.recordId == "str0"

    assert len(record_1.slots) == 4
    assert record_1.createdDate == datetime.date(2017, 4, 12)
    assert record_1.diagnosis == "str0"
    assert record_1.prescription == "str0"
    assert record_1.recordId == "str1"

    assert len(record_2.slots) == 4
    assert record_2.createdDate == datetime.date(2037, 11, 17)
    assert record_2.diagnosis == "str2"
    assert record_2.prescription == "str2"
    assert record_2.recordId == "str0"

    # MedicalAppointment.record field
    assert appointment_0.record == record_2
    assert appointment_1.record == record_1
    assert appointment_2.record == record_0

    # MedicalRecord.appointment field
    assert record_0.appointment == appointment_2
    assert record_1.appointment == appointment_1
    assert record_2.appointment == appointment_0

    # Doctor.scheduledAppointments field
    assert len(doctor_0.scheduledAppointments) == 3
    assert appointment_0 in doctor_0.scheduledAppointments
    assert appointment_1 in doctor_0.scheduledAppointments
    assert appointment_2 in doctor_0.scheduledAppointments

    # MedicalAppointment.attendingDoctor field
    assert appointment_0.attendingDoctor == doctor_0
    assert appointment_1.attendingDoctor == doctor_0
    assert appointment_2.attendingDoctor == doctor_0

    # Patient.appointments field
    assert patient_0.appointments == appointment_1
    assert len(patient_1.appointments) == 2
    assert appointment_0 in patient_1.appointments
    assert appointment_2 in patient_1.appointments

    # MedicalAppointment.patient field
    assert appointment_0.patient == patient_1
    assert appointment_1.patient == patient_0
    assert appointment_2.patient == patient_1
