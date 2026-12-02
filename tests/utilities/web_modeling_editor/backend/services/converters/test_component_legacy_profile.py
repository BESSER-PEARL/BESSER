"""Component diagrams and B-UML files saved with the agentic profile before 8.11.

The JSON importer (v4 ``{nodes, edges}``) and the B-UML importer read the retired
kinds and permissions the same way; see ``converters/component_legacy.py``.
"""

import pathlib

from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.component_diagram_converter import (
    component_buml_to_json,
    component_object_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
    project_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.component_diagram_processor import (
    process_component_diagram,
)
from tests.utilities.web_modeling_editor.backend.services.converters.test_component_converters import (
    _diagram,
    _edge,
    _node,
)

# B-UML written by the 8.10 exporter with the retired profile: «has», «revises»,
# «delegates», «implements», a permission and a two-way collaboration.
DATA = pathlib.Path(__file__).parent / "data"
LEGACY_COMPONENT_FILE = (DATA / "legacy_component_profile.py").read_text(encoding="utf-8")
LEGACY_PROJECT_FILE = (DATA / "legacy_component_project.py").read_text(encoding="utf-8")
LEGACY_READ_AS = {
    "has": "knows", "revises": "submits", "revises-peer": "revises", "delegates": "delegates",
    "implements": "implements", "collab": "collaborates", "uses": "uses", "supervises": "supervises",
}


def _legacy_component_wire() -> dict:
    """The diagram the legacy fixtures were exported from, as v4 JSON."""
    def component(name, stereotype):
        return _node(name.lower(), "component", 0, 0, 100, 80, {"name": name, "stereotype": stereotype})

    def dependency(edge_id, source, target, stereotype):
        return _edge(edge_id, "ComponentDependency", source, target, [], stereotype=stereotype)

    nodes = [component("Coder", "solution"), component("Tester", "solution"), component("Lead", "supervision"),
             component("Search", "skill"), component("Git", "tool")]
    edges = [
        dependency("has", "coder", "search", "has"), dependency("revises", "coder", "lead", "revises"),
        dependency("revises-peer", "coder", "tester", "revises"), dependency("delegates", "lead", "coder", "delegates"),
        dependency("implements", "git", "search", "implements"),
        dependency("collab", "coder", "tester", "collaborates"),
        dependency("collab-back", "tester", "coder", "collaborates"),
        dependency("uses", "coder", "git", "uses {permission: repo:write}"),
        dependency("supervises", "lead", "coder", "supervises"),
    ]
    return _diagram("Legacy", nodes, edges)


def _stereotypes_by_id(diagram: dict) -> dict:
    return {edge["id"]: edge["data"].get("stereotype") for edge in diagram["edges"]}


def _class_names(project: dict) -> set:
    return {node["data"].get("name") for node in project["diagrams"]["ClassDiagram"][0]["model"]["nodes"]}


class TestLegacyComponentProfile:
    def test_removed_kind_in_python_is_read_like_the_json_importer(self):
        # HAS becomes KNOWS only towards a Skill; elsewhere it stays a plain «has» dependency.
        source = (
            "coder = AgenticComponent(name='Coder', agent_category=AgentCategory.SOLUTION)\n"
            "search = Skill(name='Search')\n"
            "git = Tool(name='Git')\n"
            "component_model = AgenticComponentModel(name='M')\n"
            "component_model.add_component(coder)\n"
            "component_model.add_component(search)\n"
            "component_model.add_component(git)\n"
            "component_model.add_relationship(AgenticEdge("
            "source=coder, target=search, kind=AgenticEdgeKind.HAS, name='to_skill'))\n"
            "component_model.add_relationship(AgenticEdge("
            "source=coder, target=git, kind=AgenticEdgeKind.HAS, name='to_tool'))\n"
        )
        warnings = []
        edges = component_buml_to_json(source, warnings)["edges"]
        assert {edge["data"]["name"]: edge["data"]["stereotype"] for edge in edges} == {
            "to_skill": "knows", "to_tool": "has",
        }
        assert len(warnings) == 2

    def test_legacy_file_reads_like_the_json_importer(self):
        # Every construct the 8.10 exporter writes for the retired profile, read by both importers.
        warnings = []
        result = component_buml_to_json(LEGACY_COMPONENT_FILE, warnings)
        assert _stereotypes_by_id(result) == LEGACY_READ_AS
        json_result = component_object_to_json(process_component_diagram(_legacy_component_wire()))
        assert _stereotypes_by_id(json_result) == LEGACY_READ_AS
        assert "permission" not in str(result).lower()
        assert len(warnings) == 8
        assert all(w.endswith("(saved with an older Component profile)") for w in warnings)
        assert any("HAS of 'Coder' -> 'Search' as KNOWS" in w for w in warnings)
        assert any("REVISES of 'Coder' -> 'Tester' as a plain dependency" in w for w in warnings)
        assert any("collaborations between 'Coder' and 'Tester'" in w for w in warnings)

    def test_legacy_granted_permission_and_model_permissions_are_dropped(self):
        source = (
            "lead = AgenticComponent(name='Lead', agent_category=AgentCategory.SUPERVISION)\n"
            "merge = Permission(name='merge', scope='repo:merge')\n"
            "component_model = AgenticComponentModel(name='M', permissions=[merge])\n"
            "component_model.add_component(lead)\n"
            "component_model.add_permission(merge)\n"
            "grant = AgenticEdge(source=lead, target=merge, kind=AgenticEdgeKind.GRANTED)\n"
            "grant.layout = {'id': 'grant'}\n"
            "component_model.add_relationship(grant)\n"
        )
        warnings = []
        result = component_buml_to_json(source, warnings)
        assert result["nodes"] and result["edges"] == []
        assert ["merge" in w for w in warnings] == [True, True]
        assert "GRANTED dependency 'Lead' -> 'merge'" in warnings[1]

    def test_legacy_project_imports_every_diagram(self):
        warnings = []
        project = project_to_json(LEGACY_PROJECT_FILE, warnings)
        component, = project["diagrams"]["ComponentDiagram"]
        assert _stereotypes_by_id(component["model"]) == LEGACY_READ_AS
        assert "Book" in _class_names(project)
        assert len(warnings) == 8

    def test_a_component_section_that_does_not_load_is_skipped(self):
        broken = LEGACY_PROJECT_FILE.replace("AgenticEdgeKind.SUPERVISES", "AgenticEdgeKind.OVERSEES")
        warnings = []
        project = project_to_json(broken, warnings)
        assert "Book" in _class_names(project)
        component, = project["diagrams"]["ComponentDiagram"]
        assert component["model"]["nodes"] == []
        skipped, = warnings  # not what the section read before it failed
        assert skipped.startswith("Skipped the Component diagram")
        assert "'AgenticEdgeKind' has no attribute 'OVERSEES'" in skipped

    def test_legacy_file_warnings_reach_the_import_response(self, client):
        response = client.post("/besser_api/get-json-model", files={
            "buml_file": ("legacy.py", LEGACY_COMPONENT_FILE.encode(), "text/plain"),
        })
        assert response.status_code == 200, response.text
        warnings = response.json()["warnings"]
        assert len(warnings) == 8
        assert {w["code"] for w in warnings} == {"buml-import-repaired"}
