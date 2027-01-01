"""``add-export``, ``add-summary``, ``add-action``, ``add-record-page`` and ``add-screen --where``: what people ask of
most business apps, in one command each. The pages and routes are read from the app that is generated."""

import csv
import io
import logging

import pytest

from tests.generators.backend.generated_app import booted

SCHOOL = '''\
set-enum Progress PLANNED RUNNING ENDED
add-class Teacher name:str "password:str?"
add-class Course title:str fee:float=0 progress:Progress=PLANNED "starts:date?" "ended_on:date?"
add-class Student name:str
add-association teaches "teacher:Teacher[0..1]" "courses:Course[*]"
add-association-class Enrolment "attended:Course[*]" "students:Student[*]" "grade:int?"
add-screen Course
add-screen Teacher
'''


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


@pytest.fixture
def change(besser, tmp_path):
    assert besser("init", "--kind", "gui", "--empty").returncode == 0
    (tmp_path / "school.txt").write_text(SCHOOL, encoding="utf-8")

    def run(*args, refused=""):
        result = besser("model", *args)
        assert (result.returncode != 0) == bool(refused), result.stdout + result.stderr
        assert refused in result.stderr
        return result.stdout
    run("batch", "school.txt")
    return run


@pytest.fixture
def model(tmp_path):
    return lambda: (tmp_path / "model.py").read_text(encoding="utf-8")


@pytest.fixture
def app(besser, tmp_path):
    def build():
        result = besser("generate", "web_app", "model.py", "-o", "app", "--option", "tests=true")
        assert result.returncode == 0, result.stdout + result.stderr
        return tmp_path / "app"
    return build


def _page(app, name):
    return (app / "frontend" / "src" / "pages" / f"{name}.tsx").read_text(encoding="utf-8")


def test_a_list_as_csv_and_as_a_summary(change, app):
    pytest.importorskip("fastapi")
    assert "GET /course/export/" in change("add-export", "Course", "title", "Price=fee", "teacher.name")
    change("add-summary", "Course", "--by", "progress", "--of", "fee")
    change("add-summary", "Course", "--by", "teacher.name", "--route", "/load/teachers")
    folder = app()
    with booted(folder / "backend") as (client, _):
        assert client.post("/teacher/", json={"name": "Ada", "password": "x"}).status_code == 200
        for title, fee, teacher in (("Maths", 30, 1), ("Art", 10, None)):
            assert client.post("/course/", json={"title": title, "fee": fee, "teacher": teacher}).status_code == 200
        assert list(csv.reader(io.StringIO(client.get("/course/export/").text))) == [
            ["title", "Price", "teacher"], ["Maths", "30.0", "Ada"], ["Art", "10.0", ""]]
        assert client.get("/course/summary/").json() == [
            {"progress": "PLANNED", "count": 2, "sum": 40.0, "average": 20.0, "share": 1.0}]
        assert {row["teacher"]: row["count"] for row in client.get("/load/teachers").json()} == {"Ada": 1, None: 1}


def test_an_export_without_columns_has_all_a_list_shows(change):
    assert "(id, title, fee, progress, starts, ended_on, teacher)" in change("add-export", "Course")
    assert "(id, name)" in change("add-export", "Teacher")  # not the password
    assert "(grade, attended, students)" in change("add-export", "Enrolment")


@pytest.mark.parametrize("line, said", [
    (["add-export", "Course", "price"], "'price' is no value of a Course"),
    (["add-export", "Teacher", "password"], "stored secret"),
    (["add-export", "Course", "teacher.password"], "stored secret"),
    (["add-export", "Course", "--route", "/student/1"], "GET /student/{student_id}/ answers"),
    (["add-export", "Course", "--route", "/course/count"], "GET /course/count/ answers"),
    (["add-export", "Course", "--route", "no spaces"], "is not an address"),
    (["add-summary", "Course", "--by", "progress", "--of", "title"], "title is no number"),
    (["add-summary", "Course", "--by", "fee", "--of", "fee"], "are both fee"),
    (["add-summary", "Teacher", "--by", "password"], "stored secret"),
    (["add-action", "Course", "title", "fee=1"], "has a member 'title' already"),
    (["add-action", "Course", "two words", "fee=1"], "is not a name"),
    (["add-action", "Course", "end", "progress=LOST"], "'LOST' is not a literal of Progress"),
    (["add-action", "Course", "end", "title="], "it is not optional"),
    (["add-action", "Course", "end", "fee"], "is no change"),
    (["add-record-page", "Student"], "no table of Student opens the page"),
])
def test_what_cannot_be_is_refused_with_the_reason(change, model, line, said):
    before = model()
    change(*line, refused=said)
    assert model() == before


def test_an_action_changes_a_record_only_when_it_may(change, app):
    pytest.importorskip("fastapi")
    change("add-action", "Course", "end", "progress=ENDED", "ended_on=today", "--when", "progress = RUNNING and fee > 0")
    change("add-action", "Course", "start", "progress=RUNNING", "ended_on=")
    folder = app()
    page = _page(folder, "Courses")
    assert 'endpoint="/course/{course_id}/methods/end/" label="End"' in page and 'instanceSourceTableId="course_table"' in page
    with booted(folder / "backend") as (client, _):
        client.post("/course/", json={"title": "Maths", "fee": 30})
        refused = client.post("/course/1/methods/end/", json={})
        assert (refused.status_code, refused.json()["detail"]) == (400, "End is not possible: progress is PLANNED")
        assert client.post("/course/1/methods/start/", json={}).status_code == 200
        assert client.post("/course/1/methods/end/", json={}).status_code == 200
        course = client.get("/course/1/").json()["course"]
        assert course["progress"] == "ENDED" and course["ended_on"]


def test_a_page_of_some_records_beside_the_page_of_all(change, app):
    said = change("add-screen", "Course", "--title", "Late courses", "--where", "progress != ENDED and starts < today")
    assert "where progress != 'ENDED' and starts < 'today'" in said
    folder = app()
    assert '"filter_expression": "progress != \'ENDED\' and starts < \'today\'"' in _page(folder, "LateCourses")
    assert "filter_expression" not in _page(folder, "Courses")
    change("add-screen", "Course", "--title", "Again", "--where", "progress != ENDED and starts < today",
           refused="screen LateCourses shows Course where")


def test_the_page_of_one_record_has_what_belongs_to_it(change, app):
    change("add-action", "Course", "end", "progress=ENDED")
    assert "its students (Enrolment)" in change("add-record-page", "Course")
    assert "its courses (Course)" in change("add-record-page", "Teacher")
    change("add-action", "Course", "start", "progress=RUNNING")
    change("add-screen", "Course", "--title", "Running", "--where", "progress == RUNNING")
    folder = app()
    course, teacher = _page(folder, "Course"), _page(folder, "Teacher")
    assert 'path="/course/:id"' in (folder / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert '"rowScreenPath": "/course"' in _page(folder, "Courses") + teacher
    for page in (_page(folder, "Courses"), _page(folder, "Running"), teacher):  # every list of courses opens it
        assert '"rowScreenPath": "/course"' in page
    assert all(f'id="course_{name}_here"' in course for name in ("end", "start"))  # added before the page and after
    assert '{"label": "Student", "column_type": "lookup", "path": "students"' in course
    assert '"label": "Teacher"' not in teacher  # every row of it is of the teacher whose page it is


def test_a_rename_is_followed_everywhere(besser, change, model):
    for line in (["add-export", "Course"], ["add-summary", "Course", "--by", "teacher.name", "--of", "fee"],
                 ["add-action", "Course", "end", "progress=ENDED", "--when", "progress == RUNNING"],
                 ["add-record-page", "Course"]):
        change(*line)
    for old, new in (("Course.fee", "price"), ("Teacher.name", "label"), ("Course.teacher", "tutor"),
                     ("Progress.ENDED", "DONE"), ("Course.progress", "state"), ("Course.summary", "load"),
                     ("Course", "Lesson")):
        change("rename", old, new)
    text = model()
    assert r'\"state\": self.state, ' in text and r'\"tutor\": self.tutor.label}' in text
    assert r'def load(self):\n    \"\"\"GET summary/ as summary\"\"\"\n    return {\"tutor\": self.tutor.label, \"price\": ' \
           'self.price}' in text
    assert "self.state = Progress.DONE" in text and 'route_path="/lesson"' in text
    info = besser("info", "--class", "Lesson").stdout
    assert "GET /lesson/export/" in info and "GET /lesson/summary/" in info
    assert besser("validate").returncode == 0


def test_what_is_removed_leaves_nothing_behind(besser, change, model):
    change("add-export", "Course")
    change("add-summary", "Course", "--by", "progress")
    change("add-action", "Course", "end", "fee=0")
    change("add-record-page", "Teacher")
    assert "its column from Course.export" in change("remove", "Course.starts")
    assert "starts" not in model()
    change("remove", "Course.progress", refused="besser model remove Course.summary")
    change("remove", "Course.summary")
    change("remove", "Course.progress")
    change("remove", "Course.export")
    assert "button course_end_button" in change("remove", "Course.end")
    assert "table teacher_record_courses" in change("remove", "teaches")
    change("remove-page", "/teacher")
    assert "row_screen" not in model()
    change("remove", "Course")
    assert besser("validate").returncode == 0


def test_the_page_of_one_record_goes_with_its_class_only(besser, change, model):
    change("add-record-page", "Teacher")
    change("remove", "Course")
    assert 'route_path="/teacher"' in model()
    change("remove", "Teacher")
    assert "record_class" not in model() and besser("validate").returncode == 0


def test_the_editor_keeps_what_the_commands_write(besser, change, tmp_path):
    """Through the editor's JSON and back: the same addresses, buttons and pages."""
    for line in (["add-export", "Course"], ["add-action", "Course", "end", "progress=ENDED"],
                 ["add-record-page", "Teacher"], ["add-screen", "Course", "--title", "Ended", "--where", "progress == ENDED"]):
        change(*line)
    assert besser("convert", "model.py", "-o", "school.json").returncode == 0
    back = besser("convert", "school.json", "-o", "back.py")
    assert back.returncode == 0, back.stdout + back.stderr
    result = besser("generate", "web_app", "back.py", "-o", "again")
    assert result.returncode == 0, result.stdout + result.stderr
    after = {name: _page(tmp_path / "again", name) for name in ("Courses", "Teacher", "Ended")}
    assert "/methods/end/" in after["Courses"]
    assert "RecordDetails" in after["Teacher"] and '"filter_expression": "progress == \'ENDED\'"' in after["Ended"]
    assert "/course/export/" in (tmp_path / "again" / "backend" / "routers" / "course.py").read_text(encoding="utf-8")


def test_a_button_on_an_address_is_said_and_the_client_has_no_function_for_it(change, tmp_path, caplog, monkeypatch):
    from besser.cli.loading import load_python_text
    from besser.generators.backend.api_contract import build_api_contract
    from besser.generators.react.api_client import client_functions
    from besser.generators.web_app import WebAppGenerator

    change("add-action", "Course", "end", "progress=ENDED")
    change("add-export", "Course")
    path = tmp_path / "model.py"
    text = path.read_text(encoding="utf-8").replace("method_btn=Course_end", "method_btn=Course_export")
    found, _ = load_python_text(path, text)
    domain, gui = found.of_kind("domain")[0].model, found.of_kind("gui")[0].model
    monkeypatch.setattr(logging.root.manager, "disable", 0)
    WebAppGenerator(domain, gui, output_dir=str(tmp_path / "app")).generate()
    assert "A button runs Course.export, which is an address" in caplog.text
    functions = client_functions(build_api_contract(domain))
    assert "courseApi.methods.end" in functions and "courseApi.methods.export" not in functions
