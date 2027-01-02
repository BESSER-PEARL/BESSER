"""Translation of Alloy instances (XML) of the school model into B-UML object models.

The instances in ``alloy_instances/school`` were generated from ``school_model`` with
``AlloySolver.generate_object_models_to_files(scope=3, num_models=30)``: they are the solutions 4, 5 and 7.
Both ``Student`` and ``Subject`` have an end named ``exams``, of different associations.
"""
import datetime
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.services.validators.alloy import AlloySolver
from tests.generators.alloy.BUML_school_model import school_model  # noqa: F401
from tests.utilities.web_modeling_editor.backend.services.validators.alloy.utils_alloy_solver import needs_alloy

# Creating an AlloySolver needs JAVA_HOME and BESSER_ALLOY_JAR
pytestmark = needs_alloy

INSTANCES_DIR = Path(__file__).parent / "alloy_instances" / "school"


@pytest.fixture
def object_models(school_model, tmp_path):  # noqa: F811
    """The object models of the saved instances, converted with the specification they were generated from."""
    solver = AlloySolver(school_model, output_dir=str(tmp_path))
    solver.generate_specification(scope=3)
    xml_files = [str(INSTANCES_DIR / f"instance_{i}.xml") for i in range(3)]
    return solver._instances_to_object_models(xml_files)


def test_one_object_model_per_instance(object_models):
    assert len(object_models) == 3
    assert object_models[0].name == "Object_Diagram_0"
    assert object_models[1].name == "Object_Diagram_1"
    assert object_models[2].name == "Object_Diagram_2"


def test_three_exams_of_a_student(object_models):
    object_model = object_models[0]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 7
    assert len(object_model.links) == 9

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    student_0 = objects["Student_0"]
    subject_0 = objects["Subject_0"]
    subject_1 = objects["Subject_1"]
    professor_0 = objects["Professor_0"]
    exam_0 = objects["Exam_0"]
    exam_1 = objects["Exam_1"]
    exam_2 = objects["Exam_2"]
    assert student_0.classifier.name == "Student"
    assert subject_0.classifier.name == "Subject"
    assert subject_1.classifier.name == "Subject"
    assert professor_0.classifier.name == "Professor"
    assert exam_0.classifier.name == "Exam"
    assert exam_1.classifier.name == "Exam"
    assert exam_2.classifier.name == "Exam"

    # Student attributes
    assert len(student_0.slots) == 4
    assert student_0.birthDate == datetime.date(2033, 12, 31)
    assert student_0.email == "str0"
    assert student_0.fullName == "str1"
    assert student_0.studentId == "str1"

    # Subject attributes
    assert len(subject_0.slots) == 3
    assert subject_0.credits == 14
    assert subject_0.name == "str2"
    assert subject_0.subjectId == "str2"

    assert len(subject_1.slots) == 3
    assert subject_1.credits == 13
    assert subject_1.name == "str2"
    assert subject_1.subjectId == "str2"

    # Professor attributes
    assert len(professor_0.slots) == 3
    assert professor_0.department == "str0"
    assert professor_0.fullName == "str1"
    assert professor_0.professorId == "str1"

    # Exam attributes
    assert len(exam_0.slots) == 3
    assert exam_0.examDate == datetime.date(2037, 11, 17)
    assert exam_0.examId == "str2"
    assert exam_0.grade == 10

    assert len(exam_1.slots) == 3
    assert exam_1.examDate == datetime.date(2033, 12, 31)
    assert exam_1.examId == "str1"
    assert exam_1.grade == 9

    assert len(exam_2.slots) == 3
    assert exam_2.examDate == datetime.date(2017, 4, 12)
    assert exam_2.examId == "str0"
    assert exam_2.grade == 10

    # Student.subjects field
    assert student_0.subjects == subject_0

    # Subject.students field
    assert subject_0.students == student_0

    # Student.exams field
    assert len(student_0.exams) == 3
    assert exam_0 in student_0.exams
    assert exam_1 in student_0.exams
    assert exam_2 in student_0.exams

    # Exam.student field
    assert exam_0.student == student_0
    assert exam_1.student == student_0
    assert exam_2.student == student_0

    # Subject.exams field
    assert len(subject_0.exams) == 2
    assert exam_1 in subject_0.exams
    assert exam_2 in subject_0.exams
    assert subject_1.exams == exam_0

    # Exam.subject field
    assert exam_0.subject == subject_1
    assert exam_1.subject == subject_0
    assert exam_2.subject == subject_0

    # Professor.subjectsTaught field
    assert len(professor_0.subjectsTaught) == 2
    assert subject_0 in professor_0.subjectsTaught
    assert subject_1 in professor_0.subjectsTaught

    # Subject.teacher field
    assert subject_0.teacher == professor_0
    assert subject_1.teacher == professor_0


def test_three_students_of_a_subject(object_models):
    object_model = object_models[1]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 10
    assert len(object_model.links) == 10

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    student_0 = objects["Student_0"]
    student_1 = objects["Student_1"]
    student_2 = objects["Student_2"]
    subject_0 = objects["Subject_0"]
    subject_1 = objects["Subject_1"]
    subject_2 = objects["Subject_2"]
    professor_0 = objects["Professor_0"]
    professor_1 = objects["Professor_1"]
    exam_0 = objects["Exam_0"]
    exam_1 = objects["Exam_1"]
    assert student_0.classifier.name == "Student"
    assert student_1.classifier.name == "Student"
    assert student_2.classifier.name == "Student"
    assert subject_0.classifier.name == "Subject"
    assert subject_1.classifier.name == "Subject"
    assert subject_2.classifier.name == "Subject"
    assert professor_0.classifier.name == "Professor"
    assert professor_1.classifier.name == "Professor"
    assert exam_0.classifier.name == "Exam"
    assert exam_1.classifier.name == "Exam"

    # Student attributes
    assert len(student_0.slots) == 4
    assert student_0.birthDate == datetime.date(2037, 11, 17)
    assert student_0.email == "str0"
    assert student_0.fullName == "str0"
    assert student_0.studentId == "str2"

    assert len(student_1.slots) == 4
    assert student_1.birthDate == datetime.date(2033, 12, 31)
    assert student_1.email == "str1"
    assert student_1.fullName == "str2"
    assert student_1.studentId == "str0"

    assert len(student_2.slots) == 4
    assert student_2.birthDate == datetime.date(2037, 11, 17)
    assert student_2.email == "str2"
    assert student_2.fullName == "str1"
    assert student_2.studentId == "str2"

    # Subject attributes
    assert len(subject_0.slots) == 3
    assert subject_0.credits == 13
    assert subject_0.name == "str2"
    assert subject_0.subjectId == "str2"

    assert len(subject_1.slots) == 3
    assert subject_1.credits == 14
    assert subject_1.name == "str2"
    assert subject_1.subjectId == "str2"

    assert len(subject_2.slots) == 3
    assert subject_2.credits == 15
    assert subject_2.name == "str2"
    assert subject_2.subjectId == "str2"

    # Professor attributes
    assert len(professor_0.slots) == 3
    assert professor_0.department == "str1"
    assert professor_0.fullName == "str1"
    assert professor_0.professorId == "str2"

    assert len(professor_1.slots) == 3
    assert professor_1.department == "str0"
    assert professor_1.fullName == "str2"
    assert professor_1.professorId == "str1"

    # Exam attributes
    assert len(exam_0.slots) == 3
    assert exam_0.examDate == datetime.date(2037, 11, 17)
    assert exam_0.examId == "str2"
    assert exam_0.grade == 9

    assert len(exam_1.slots) == 3
    assert exam_1.examDate == datetime.date(2033, 12, 31)
    assert exam_1.examId == "str1"
    assert exam_1.grade == 10

    # Student.subjects field
    assert student_0.subjects == subject_1
    assert student_1.subjects == subject_1
    assert student_2.subjects == subject_1

    # Subject.students field
    assert len(subject_1.students) == 3
    assert student_0 in subject_1.students
    assert student_1 in subject_1.students
    assert student_2 in subject_1.students

    # Student.exams field
    assert len(student_2.exams) == 2
    assert exam_0 in student_2.exams
    assert exam_1 in student_2.exams

    # Exam.student field
    assert exam_0.student == student_2
    assert exam_1.student == student_2

    # Subject.exams field
    assert subject_1.exams == exam_1
    assert subject_2.exams == exam_0

    # Exam.subject field
    assert exam_0.subject == subject_2
    assert exam_1.subject == subject_1

    # Professor.subjectsTaught field
    assert len(professor_0.subjectsTaught) == 3
    assert subject_0 in professor_0.subjectsTaught
    assert subject_1 in professor_0.subjectsTaught
    assert subject_2 in professor_0.subjectsTaught

    # Subject.teacher field
    assert subject_0.teacher == professor_0
    assert subject_1.teacher == professor_0
    assert subject_2.teacher == professor_0


def test_a_student_of_two_subjects(object_models):
    object_model = object_models[2]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 11
    assert len(object_model.links) == 11

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    student_0 = objects["Student_0"]
    student_1 = objects["Student_1"]
    student_2 = objects["Student_2"]
    subject_0 = objects["Subject_0"]
    subject_1 = objects["Subject_1"]
    subject_2 = objects["Subject_2"]
    professor_0 = objects["Professor_0"]
    professor_1 = objects["Professor_1"]
    professor_2 = objects["Professor_2"]
    exam_0 = objects["Exam_0"]
    exam_1 = objects["Exam_1"]
    assert student_0.classifier.name == "Student"
    assert student_1.classifier.name == "Student"
    assert student_2.classifier.name == "Student"
    assert subject_0.classifier.name == "Subject"
    assert subject_1.classifier.name == "Subject"
    assert subject_2.classifier.name == "Subject"
    assert professor_0.classifier.name == "Professor"
    assert professor_1.classifier.name == "Professor"
    assert professor_2.classifier.name == "Professor"
    assert exam_0.classifier.name == "Exam"
    assert exam_1.classifier.name == "Exam"

    # Student attributes
    assert len(student_0.slots) == 4
    assert student_0.birthDate == datetime.date(2037, 11, 17)
    assert student_0.email == "str2"
    assert student_0.fullName == "str2"
    assert student_0.studentId == "str1"

    assert len(student_1.slots) == 4
    assert student_1.birthDate == datetime.date(2033, 12, 31)
    assert student_1.email == "str1"
    assert student_1.fullName == "str1"
    assert student_1.studentId == "str2"

    assert len(student_2.slots) == 4
    assert student_2.birthDate == datetime.date(2037, 11, 17)
    assert student_2.email == "str2"
    assert student_2.fullName == "str2"
    assert student_2.studentId == "str1"

    # Subject attributes
    assert len(subject_0.slots) == 3
    assert subject_0.credits == 14
    assert subject_0.name == "str2"
    assert subject_0.subjectId == "str2"

    assert len(subject_1.slots) == 3
    assert subject_1.credits == 15
    assert subject_1.name == "str2"
    assert subject_1.subjectId == "str2"

    assert len(subject_2.slots) == 3
    assert subject_2.credits == 13
    assert subject_2.name == "str2"
    assert subject_2.subjectId == "str2"

    # Professor attributes
    assert len(professor_0.slots) == 3
    assert professor_0.department == "str2"
    assert professor_0.fullName == "str2"
    assert professor_0.professorId == "str2"

    assert len(professor_1.slots) == 3
    assert professor_1.department == "str2"
    assert professor_1.fullName == "str1"
    assert professor_1.professorId == "str1"

    assert len(professor_2.slots) == 3
    assert professor_2.department == "str1"
    assert professor_2.fullName == "str2"
    assert professor_2.professorId == "str2"

    # Exam attributes
    assert len(exam_0.slots) == 3
    assert exam_0.examDate == datetime.date(2037, 11, 17)
    assert exam_0.examId == "str2"
    assert exam_0.grade == 10

    assert len(exam_1.slots) == 3
    assert exam_1.examDate == datetime.date(2033, 12, 31)
    assert exam_1.examId == "str1"
    assert exam_1.grade == 9

    # Student.subjects field
    assert student_0.subjects == subject_1
    assert len(student_1.subjects) == 2
    assert subject_0 in student_1.subjects
    assert subject_2 in student_1.subjects
    assert student_2.subjects == subject_1

    # Subject.students field
    assert subject_0.students == student_1
    assert len(subject_1.students) == 2
    assert student_0 in subject_1.students
    assert student_2 in subject_1.students
    assert subject_2.students == student_1

    # Student.exams field
    assert student_1.exams == exam_1
    assert student_2.exams == exam_0

    # Exam.student field
    assert exam_0.student == student_2
    assert exam_1.student == student_1

    # Subject.exams field
    assert subject_1.exams == exam_1
    assert subject_2.exams == exam_0

    # Exam.subject field
    assert exam_0.subject == subject_2
    assert exam_1.subject == subject_1

    # Professor.subjectsTaught field
    assert len(professor_1.subjectsTaught) == 3
    assert subject_0 in professor_1.subjectsTaught
    assert subject_1 in professor_1.subjectsTaught
    assert subject_2 in professor_1.subjectsTaught

    # Subject.teacher field
    assert subject_0.teacher == professor_1
    assert subject_1.teacher == professor_1
    assert subject_2.teacher == professor_1
