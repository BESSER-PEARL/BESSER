"""A chart's "Which records" (``context-end``) is the ``context_end`` of each of its series: it survives
editor JSON -> GUIModel -> Python code -> editor JSON, and a chart without it gains nothing."""
import json
import logging

from besser.BUML.metamodel.gui import GUIModel
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.gui_diagram_converter import (
    _serialize_gui_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
    project_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.project_converter import (
    json_to_buml_project,
)


def _class(name, *attributes):
    return {"id": f"cls-{name}", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
            "data": {"name": name, "methods": [],
                     "attributes": [{"id": f"attr-{name}-{attribute}", "name": attribute, "visibility": "public",
                                     "attributeType": kind} for attribute, kind in attributes]}}


CLASS_DIAGRAM = {
    "version": "4.0.0", "type": "ClassDiagram", "title": "Domain",
    "nodes": [_class("Project", ("name", "str")), _class("Task", ("status", "str"), ("hours", "float")),
              _class("Person", ("name", "str"))],
    "edges": [{"id": "rel-tasks", "type": "ClassBidirectional", "source": "cls-Project", "target": "cls-Task",
               "data": {"name": "tasks", "sourceRole": "project", "sourceMultiplicity": "1",
                        "targetRole": "tasks", "targetMultiplicity": "0..*"}}],
}


def _chart(chart_id, *series, **attributes):
    return {"type": "bar-chart", "attributes": {
        "id": chart_id, "chart-title": chart_id, **{key.replace("_", "-"): value for key, value in attributes.items()},
        "series": json.dumps([{"name": f"Series {index}", "label-field": "status", **one}
                              for index, one in enumerate(series)])}}


def _page(page_id, *components, **keys):
    return {"id": page_id, "name": page_id.title(), "route_path": f"/{page_id}", **keys,
            "frames": [{"component": {"type": "wrapper", "attributes": {"id": page_id},
                                      "components": list(components)}}]}


TASKS, PEOPLE = {"data-source": "cls-Task", "data-field": "hours"}, {"data-source": "cls-Person"}
PROJECT = {"styles": [], "pages": [
    _page("project", _chart("of-project", TASKS, TASKS, context_end="tasks"), _chart("mixed", TASKS, PEOPLE, context_end="tasks"),
          record_class="cls-Project"),
    _page("home", _chart("all", TASKS), _chart("no-record", TASKS, context_end="tasks"), is_main_page=True),
]}


def _read(gui, class_diagram=CLASS_DIAGRAM):
    return process_gui_diagram(gui, class_diagram, process_class_diagram({"title": "Domain", "model": class_diagram}))


def _charts(gui_model):
    return {element.component_id: element for module in gui_model.modules for screen in module.screens
            for element in screen.view_elements}


def _ends(gui_model):
    """Per chart, what each series is kept to: the name of the end, None for all records, "-" for no records."""
    return {chart_id: [("-" if series.data_binding is None else getattr(series.data_binding.context_end, "name", None))
                       for series in chart.series]
            for chart_id, chart in _charts(gui_model).items()}


EXPECTED = {
    "of-project": ["tasks", "tasks"],
    # A series of another class has no records of the open project: it stays empty, and does not show everybody
    "mixed": ["tasks", "-"],
    "all": [None],
    # A page without a record has no open record: all records, as a table there
    "no-record": [None],
}


def _stored(gui):
    return {component["attributes"]["id"]: component["attributes"]
            for page in gui["pages"] for component in page["frames"][0]["component"]["components"]}


def test_the_setting_of_a_chart_is_read_into_its_series():
    assert _ends(_read(PROJECT)) == EXPECTED


def test_it_is_written_once_on_the_chart():
    gui_model = _read(PROJECT)
    for chart in _charts(gui_model).values():
        chart.custom_attributes = {}  # only the model speaks

    stored = _stored(json.loads(json.dumps(_serialize_gui_model(gui_model))))

    assert stored["of-project"]["context-end"] == "tasks"
    assert "context-end" not in stored["all"]
    assert all("context-end" not in series for chart in stored.values() for series in json.loads(chart["series"]))
    assert _ends(_read({"styles": [], "pages": _serialize_gui_model(gui_model)["pages"]}))["of-project"] == ["tasks", "tasks"]


def test_it_survives_python_code(tmp_path):
    project = json_to_buml_project(ProjectInput(id="p", type="BesserProject", name="p", createdAt="2026-12-25", diagrams={
        "ClassDiagram": [{"id": "domain", "title": "Domain", "model": CLASS_DIAGRAM}],
        "GUINoCodeDiagram": [{"id": "gui", "title": "GUI", "model": PROJECT}],
    }))
    for chart in _charts(next(model for model in project.models if isinstance(model, GUIModel))).values():
        chart.custom_attributes = {}
    path = tmp_path / "project.py"
    project_to_code(project, str(path))
    assert "context_end=" in path.read_text(encoding="utf-8")

    diagrams = project_to_json(path.read_text(encoding="utf-8"))["diagrams"]
    gui, class_diagram = ((entry[0] if isinstance(entry, list) else entry)["model"]
                          for entry in (diagrams["GUINoCodeDiagram"], diagrams["ClassDiagram"]))

    ends = _ends(_read(gui, class_diagram))
    assert (ends["of-project"], ends["all"]) == (["tasks", "tasks"], [None])


def test_a_chart_whose_relation_is_gone_is_not_shown_all_records_after_an_export(caplog):
    """The chart of a project page was kept to "chores", which the class diagram does not have: it showed nothing.
    The export dropped the choice, and the import after it bound the chart to every task."""
    gone = json.loads(json.dumps(PROJECT))
    gone["pages"][0]["frames"][0]["component"]["components"][0]["attributes"]["context-end"] = "chores"
    gui_model = _read(gone)
    assert _ends(gui_model)["of-project"] == ["-", "-"]

    exported = json.loads(json.dumps(_serialize_gui_model(gui_model)))

    assert _stored(exported)["of-project"]["context-end"] == "chores"
    assert _ends(_read({"styles": [], "pages": exported["pages"]}))["of-project"] == ["-", "-"]


def test_a_series_that_the_relation_does_not_reach_is_named(caplog):
    with caplog.at_level(logging.WARNING):
        _read(PROJECT)

    assert any("The series 'Series 1' of the chart" in message and "Person" in message
               for message in caplog.messages), caplog.messages


def test_series_kept_to_different_records_are_named_on_export(caplog):
    gui_model = _read(PROJECT)
    _charts(gui_model)["of-project"].series[1].data_binding.context_end = None
    with caplog.at_level(logging.WARNING):
        stored = _stored(_serialize_gui_model(gui_model))

    assert stored["of-project"]["context-end"] == "tasks"
    assert any("are kept to different records (tasks, or all)" in message for message in caplog.messages), caplog.messages


def test_a_model_changed_in_python_wins_over_the_stored_setting():
    gui_model = _read(PROJECT)
    for series in _charts(gui_model)["of-project"].series:
        series.data_binding.context_end = None

    assert "context-end" not in _stored(_serialize_gui_model(gui_model))["of-project"]
