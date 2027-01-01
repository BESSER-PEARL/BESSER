"""``add-export``, ``add-summary``, ``add-action``, ``add-record-page`` and ``add-screen --where``: what people ask of
most business apps, in one command each. The pages and routes are read from the app that is generated."""

import csv
import io
import logging
import re
from datetime import datetime, timedelta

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

    def run(*args, refused="", stdin=""):
        result = besser("model", *args, stdin=stdin)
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


def test_a_summary_by_the_id_of_the_record_or_of_a_linked_one(change, app):
    """These keys are in no class of the model: the app is generated, and the next command on the model works."""
    pytest.importorskip("fastapi")
    for number, (cls, by) in enumerate((("Course", "id"), ("Course", "teacher.id"), ("Enrolment", "attended.id"))):
        assert "add-chart" not in change("add-summary", cls, "--by", by, "--route", f"/by/{number}")  # no chart groups by it
    assert "--by teacher.name --kind pie" in change("add-summary", "Course", "--by", "teacher.name")
    change("add-export", "Course")
    folder = app()
    assert '`{"teacher": int, "count": int, "share": float}`' in (folder / "backend" / "API.md").read_text(encoding="utf-8")
    with booted(folder / "backend") as (client, _):
        client.post("/teacher/", json={"name": "Ada"})
        client.post("/course/", json={"title": "Maths", "teacher": 1})
        assert client.get("/by/0/").json() == [{"id": 1, "count": 1, "share": 1.0}]
        assert client.get("/by/1/").json() == [{"teacher": 1, "count": 1, "share": 1.0}]
        assert client.get("/by/2/").json() == []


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
    (["add-action", "Enrolment", "grade_it", "grade=1"], "Enrolment is an association class"),
    (["add-action", "Enrolment", "grade_it", "grade=1", "--no-button"], "Enrolment is an association class"),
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


def test_a_day_is_the_whole_day_of_a_moment_as_on_the_pages(besser, change, app):
    pytest.importorskip("fastapi")
    change("add-class", "Visit", "done:bool=false", "date:datetime?")
    for name, operator in (("before", "<"), ("until", "<="), ("on", "=="), ("besides", "!="), ("since", ">="), ("after", ">")):
        change("add-action", "Visit", name, "done=true", "--when", f"date {operator} today")
    change("add-action", "Visit", "christmas", "done=true", "--when", "date == 2026-12-25")
    assert "still has" not in besser("model", "rename", "Visit.date", "at").stderr
    today = datetime.now().replace(hour=0, minute=0, second=1, microsecond=0)
    days = {"yesterday": today - timedelta(days=1), "today": today, "tomorrow": today + timedelta(days=1),
            "never": None, "christmas": datetime(2026, 12, 25, 18)}
    may = {}
    with booted(app() / "backend") as (client, _):
        for number, (day, at) in enumerate(days.items(), 1):
            assert client.post("/visit/", json={"at": at and at.isoformat()}).status_code == 200
            may[day] = {name for name in ("before", "until", "on", "besides", "since", "after", "christmas")
                        if client.post(f"/visit/{number}/methods/{name}/", json={}).status_code == 200}
    assert may["today"] - {"christmas"} == {"until", "on", "since"}
    assert may["yesterday"] - {"christmas"} == {"before", "until", "besides"}
    assert may["tomorrow"] - {"christmas"} == {"since", "after", "besides"}
    assert may["never"] == {"besides"}
    assert "christmas" in may["christmas"]


def test_the_button_is_on_the_page_of_all_records(change, app):
    change("add-screen", "Course", "--title", "Active courses", "--where", "progress == RUNNING")  # before Courses by name
    assert "button 'End' on screen Courses" in change("add-action", "Course", "end", "progress=ENDED")
    change("remove", "Course.end")
    change("remove-page", "Courses")
    assert "button 'End' on screen ActiveCourses" in change("add-action", "Course", "end", "progress=ENDED")


def test_an_action_gets_its_button_with_the_page_that_comes_later(besser, change, app):
    """Before: neither page had the button, and no line said so."""
    change("add-class", "Task", "title:str", "open:bool=true")
    assert "no page lists Task yet: add-screen Task brings the button" in change("add-action", "Task", "finish", "open=false")
    assert "button" not in change("add-action", "Task", "reopen", "open=true", "--no-button")
    change("add-method", "Task", "forget()", "--code", "def forget(self):\n    self.open = False\n")
    change("rename", "Task.finish", "close")
    assert "button 'Close' on screen Tasks" in change("add-screen", "Task")
    change("add-record-page", "Task")
    assert "button" not in change("add-screen", "Task", "--title", "Open tasks", "--where", "open == true", "--no-menu")
    folder = app()
    assert 'id="task_close_button"' in _page(folder, "Tasks") and 'id="task_close_here"' in _page(folder, "Task")
    for page in map(_page, [folder] * 3, ("Tasks", "Task", "OpenTasks")):
        assert "methods/reopen" not in page and "methods/forget" not in page
    assert "methods/close" not in _page(folder, "OpenTasks")
    assert besser("validate").returncode == 0


def test_the_page_of_all_records_has_the_action_that_a_page_of_some_has(change, app):
    """Before: the page of some records took the button, and the later one of all records had none."""
    change("add-class", "Task", "title:str", "open:bool=true")
    change("add-action", "Task", "finish", "open=false")
    for title, condition in (("Open tasks", "open == true"), ("Done tasks", "open == false")):
        said = change("add-screen", "Task", "--title", title, "--where", condition)
        assert ("button 'Finish'" in said) == (title == "Open tasks")
    assert "button 'Finish' on screen Tasks" in change("add-screen", "Task")
    folder = app()
    assert ["methods/finish" in _page(folder, page) for page in ("OpenTasks", "DoneTasks", "Tasks")] == [True, False, True]


def test_an_action_of_a_parent_says_which_page_gets_its_button(change):
    change("add-class", "Item", "title:str", "--abstract")
    change("add-class", "Memo", "text:str", "--parent", "Item")
    assert "add-screen Item brings the button, the page of a subclass has none" in change("add-action", "Item", "close", "title=x")
    assert "button" not in change("add-screen", "Memo")
    assert "button 'Close' on screen Items" in change("add-screen", "Item")


def test_actions_come_before_the_pages_in_one_batch(besser, app):
    """In a file without pages, where the second page brings the menu."""
    assert besser("init", "--empty").returncode == 0
    lines = []
    for name in ("Task", "Note"):
        lines += [f"add-class {name} title:str open:bool=true", f"add-action {name} finish open=false"]
    lines += ["add-screen Task", "add-screen Note", "add-record-page Task", "add-record-page Note"]
    result = besser("model", "batch", "-", stdin="\n".join(lines))
    assert result.returncode == 0, result.stderr
    folder = app()
    for name in ("Task", "Note"):
        assert f'id="{name.lower()}_finish_button"' in _page(folder, f"{name}s")
        assert f'id="{name.lower()}_finish_here"' in _page(folder, name)


def test_the_page_of_one_record_has_an_action_whose_class_has_no_page_of_its_own(change, app):
    """A table on the page of another record opens it."""
    change("add-record-page", "Teacher")
    change("remove-page", "Courses")
    change("add-action", "Course", "end", "progress=ENDED")
    change("add-record-page", "Course")
    assert 'id="course_end_here"' in _page(app(), "Course")
    assert "button 'End' on screen Courses" in change("add-screen", "Course")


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


def test_the_page_of_one_record_is_not_the_main_page(change, model):
    """Before: it was made the main page, and the app opened on a page without a record."""
    change("add-record-page", "Course")
    before = model()
    change("set-main", "/course", refused="screen Course is the page of one Course: choose a list or overview page")
    assert model() == before
    change("set-main", "Teachers")


def test_the_page_of_one_record_changes_no_column_of_a_table(change, model):
    def tables():
        return re.findall(r"^(?:course|teacher)_table\w* = .*?^\)\n", model(), re.M | re.S)
    change("add-screen", "Course", "--title", "Running", "--where", "progress == RUNNING", "--no-related")
    before = tables()
    change("add-record-page", "Course")
    change("add-record-page", "Teacher")
    assert len(before) == 3 and tables() == before


def _opened(app):
    """What the menus and the navigation buttons of the generated pages lead to."""
    text = "".join(page.read_text(encoding="utf-8") for page in sorted((app / "frontend" / "src").rglob("*.tsx")))
    return set(re.findall(r'(?:href=|navigate\()"(/[^"]*)"', text))


@pytest.mark.parametrize("lines", [
    [("add-record-page", "Teacher"), ("add-menu",)],
    [("add-menu",), ("add-record-page", "Teacher")],
    [("add-record-page", "Teacher"), ("add-page", "Home", "--main")],
    [("add-record-page", "Teacher"), ("set-main", "Courses")],
    [("add-record-page", "Teacher"), ("remove-page", "Teachers")],
])
def test_no_menu_or_button_leads_to_the_page_of_one_record(besser, tmp_path, app, caplog, lines):
    """Before: it did unless the menu was there first, and a click on it did nothing."""
    assert besser("init", "--kind", "gui", "--empty").returncode == 0
    # Without a menu. The page of one record comes first by name, and the page of the teachers is the main one.
    start = "".join(f"{line} --no-menu\n" if line.startswith("add-screen") else f"{line}\n"
                    for line in reversed(SCHOOL.splitlines()) if line.startswith("add-screen"))
    classes = "".join(f"{line}\n" for line in SCHOOL.splitlines() if not line.startswith("add-screen"))
    assert besser("model", "batch", "-", stdin=f"{classes}{start}add-screen Student --no-menu\n").returncode == 0
    for line in lines:
        line = (*line, "--title", "A teacher", "--route", "/one") if "add-record-page" in line else line
        run = besser("model", *line)
        assert run.returncode == 0, run.stderr
    assert "(main page), /one" not in besser("info").stdout
    with caplog.at_level(logging.WARNING):
        folder = app()
    assert "it does nothing" not in caplog.text
    opened = _opened(folder)
    assert "/students" in opened and "/one" not in opened, opened
    assert 'path="/one/:id"' in (folder / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")


@pytest.mark.parametrize("command", [("generate", "web_app", "model.py", "-o", "app"),
                                     ("regenerate", "web_app", "model.py", "-o", "app")])
def test_a_line_that_a_generator_logs_for_each_page_is_printed_once(besser_process, change, command):
    """Before: once a page that shows the menu, 14 times in an app of eight pages."""
    change("add-record-page", "Teacher")
    change("add-screen", "Student")
    change("batch", "-", stdin="".join(f"add-link {page} 'My teacher' /teacher\n" for page in
                                       ("Courses", "Teachers", "Students")))
    if command[0] == "regenerate":
        assert besser_process("generate", *command[1:]).returncode == 0
    run = besser_process(*command)
    assert run.returncode == 0 and run.stderr.count("'My teacher' leads to the page '/teacher'") == 1, run.stderr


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


@pytest.mark.parametrize("lines", [
    [("remove-page", "Late")], [("remove-page", "Courses")], [("remove", "Course")],
    [("remove-page", "Late"), ("remove", "Course.progress")]])
def test_either_page_of_a_class_can_be_removed(besser, change, model, lines):
    change("add-screen", "Course", "--title", "Late", "--where", "progress != ENDED")
    change("add-action", "Course", "end", "progress=ENDED")
    change("add-record-page", "Course")
    for line in lines:
        change(*line)
    text = model()
    assert ('content="Late"' in text) == (lines == [("remove-page", "Courses")])
    assert ('content="Courses"' in text) == (("remove-page", "Late") in lines)
    assert besser("validate").returncode == 0


def test_the_headings_of_two_pages_are_told_apart(change, model):
    """Two pages can have a heading of one name: a page of some records, or a page titled like a class."""
    change("add-screen", "Course", "--title", "Late", "--where", "progress != ENDED")
    change("add-page", "Student")
    change("add-screen", "Student")
    change("set-title", "Late", "Overdue")
    change("rename", "Course", "Lesson")
    assert 'content="Overdue"' in model() and 'content="Lessons"' in model() and 'content="Courses"' not in model()
    change("remove-page", "Student")
    assert 'content="Students"' in model() and 'content="Student"' not in model()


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
