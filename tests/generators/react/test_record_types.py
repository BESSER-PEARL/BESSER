"""Records of an abstract class whose subclasses number their records themselves are named by their type and id.

Member 1 and Staff 1 are both person 1, so the routes of Person answer 409 without ``?type=``. The app offered
neither Edit nor Remove for them, and their page showed whichever came first.
"""
import pytest

from .conftest import class_diagram, gui_json
from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram


@pytest.fixture(params=["type", "type_"])
def people(request, tmp_path):
    """The app of an abstract Person with Member and Staff, and the name of the parameter: an attribute called
    ``type`` takes that name."""
    attributes = [("name", "str")] + ([("type", "str")] if request.param == "type_" else [])
    classes = class_diagram({"Person": attributes, "Member": [("joined", "date")], "Staff": [("job", "str")]})
    person = next(node for node in classes["nodes"] if node["id"] == "cls-Person")
    person["data"].update(stereotype="Abstract", methods=[{
        "id": "meth-greet", "name": "greet", "visibility": "public", "attributeType": "any", "implementationType": "code",
        "code": "def greet(self, other: Person):\n    return 1\n",
        "parameters": [{"id": "p-other", "name": "other", "parameterType": "Person"}]}])
    classes["edges"] += [
        {"id": f"is-{name}", "type": "ClassInheritance", "source": f"cls-{name}", "target": "cls-Person",
         "data": {"points": []}} for name in ("Member", "Staff")]
    button = {"type": "action-button", "tagName": "button", "button-label": "Greet", "action-type": "run-method",
              "method-class": "cls-Person", "method": "meth-greet"}
    gui = gui_json({
        "People": [{"type": "table", "attributes": {"id": "people", "data-source": "cls-Person", "action-buttons": "true",
                                                    "row-screen": "page:page-person"}}],
        "Person": {"record_class": "cls-Person", "components": [
            {"type": "record-details", "attributes": {"id": "d", "data-gui-type": "RecordDetails", "data-source": "cls-Person"}},
            {**button, "attributes": {"id": "greet"}}]},
        "Members": [{"type": "table", "attributes": {"id": "members", "data-source": "cls-Member"}},
                    {**button, "instance-source": "members", "attributes": {"id": "greet-member"}}],
    })
    domain = process_class_diagram({"title": "Domain", "model": classes})
    ReactGenerator(model=domain, gui_model=process_gui_diagram(gui, classes, domain), output_dir=str(tmp_path),
                   components=["FormBlock"]).generate()
    return request.param, lambda *path: tmp_path.joinpath("src", *path).read_text(encoding="utf-8")


def test_the_app_knows_which_field_names_the_type(people):
    field, read = people
    assert f'"row_type_field": "{field}"' in read("pages", "People.tsx")
    assert '"actionButtons": true' in read("pages", "People.tsx")
    assert f'typeField="{field}"' in read("App.tsx")
    client = read("api", "generated", "client.ts")
    person = client[client.index("export const personApi"):]
    person = person[:person.index("\n};")]
    assert person.count(f"query: {{ {field}?: string }} = {{}}") >= 4  # get, update, delete, bulkDelete
    member = client[client.index("export const memberApi"):]
    assert f"query: {{ {field}?" not in member[:member.index("\n};")]


def test_a_method_runs_on_the_record_of_that_type(people):
    field, read = people
    button = read("pages", "Person.tsx")
    assert f'instanceTypeField="{field}"' in button and "instanceType=" not in button
    assert f'"typeField": "{field}"' in button  # the person it greets
    # The rows of a table of members do not say that they are members
    assert 'instanceType="member"' in read("pages", "Members.tsx")


def test_the_type_is_part_of_every_address(people, run_ts):
    _, read = people
    source = read("components", "runtime", "recordPath.ts")
    assert run_ts(source + '\nconsole.log(JSON.stringify([recordQuery({ id: 1, type: "staff" }, "type"),'
                           ' recordQuery({ id: 1, type_: "a b" }, "type_"), recordQuery({ id: 1, type: "x" }),'
                           ' recordQuery(null, "type")]));', name="snippet.mts") == ["?type=staff", "?type_=a+b", "", ""]
    table = read("components", "table", "TableComponent.tsx")
    assert table.count("recordQuery(") == 3  # open, change, remove
    assert "`${endpoint}${open.id}/${open.query}`" in read("components", "runtime", "FormBlock.tsx")


def test_an_address_without_the_type_shows_no_record_of_several(people):
    _, read = people
    assert 'records.length === 1 ? "ready" : records.length > 1 ? "several" : "missing"' in \
        read("components", "runtime", "recordContext.tsx")
    assert "Several records have this address." in read("components", "runtime", "RecordDetails.tsx")
