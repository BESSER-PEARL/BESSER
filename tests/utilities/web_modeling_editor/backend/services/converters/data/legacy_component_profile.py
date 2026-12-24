# Exported by the 8.10 backend (origin/development 8404dcd27) with the Component profile before 8.11: keep as is.
####################
# COMPONENT MODEL  #
####################

from besser.BUML.metamodel.uml_component import (
    AgenticComponentModel,
    AgenticComponent,
    Skill,
    Tool,
    Permission,
    AgenticEdge,
    AgentCategory,
    Locality,
    AgenticEdgeKind,
)

component_model = AgenticComponentModel(name='Legacy')

# --- Components ---
agenticcomponent_coder = AgenticComponent(name='Coder', agent_category=AgentCategory.SOLUTION)
agenticcomponent_coder.layout = {'id': 'coder', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 100, 'height': 80}, 'displayStereotype': True, 'wme_type': 'Component'}
component_model.add_component(agenticcomponent_coder)

agenticcomponent_tester = AgenticComponent(name='Tester', agent_category=AgentCategory.SOLUTION)
agenticcomponent_tester.layout = {'id': 'tester', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 100, 'height': 80}, 'displayStereotype': True, 'wme_type': 'Component'}
component_model.add_component(agenticcomponent_tester)

agenticcomponent_lead = AgenticComponent(name='Lead', agent_category=AgentCategory.SUPERVISION)
agenticcomponent_lead.layout = {'id': 'lead', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 100, 'height': 80}, 'displayStereotype': True, 'wme_type': 'Component'}
component_model.add_component(agenticcomponent_lead)

skill_search = Skill(name='Search')
skill_search.layout = {'id': 'search', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 100, 'height': 80}, 'displayStereotype': True, 'wme_type': 'Component'}
component_model.add_component(skill_search)

tool_git = Tool(name='Git')
tool_git.layout = {'id': 'git', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 100, 'height': 80}, 'displayStereotype': True, 'wme_type': 'Component'}
component_model.add_component(tool_git)

# --- Permissions ---
permission_repo_write = Permission(name='repo:write', scope='repo:write')
component_model.add_permission(permission_repo_write)

# --- Relationships ---
agenticedge_unnamed = AgenticEdge(source=agenticcomponent_coder, target=skill_search, kind=AgenticEdgeKind.HAS)
agenticedge_unnamed.layout = {'id': 'has', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed)

agenticedge_unnamed_1 = AgenticEdge(source=agenticcomponent_coder, target=agenticcomponent_lead, kind=AgenticEdgeKind.REVISES)
agenticedge_unnamed_1.layout = {'id': 'revises', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_1)

agenticedge_unnamed_2 = AgenticEdge(source=agenticcomponent_coder, target=agenticcomponent_tester, kind=AgenticEdgeKind.REVISES)
agenticedge_unnamed_2.layout = {'id': 'revises-peer', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_2)

agenticedge_unnamed_3 = AgenticEdge(source=agenticcomponent_lead, target=agenticcomponent_coder, kind=AgenticEdgeKind.DELEGATES)
agenticedge_unnamed_3.layout = {'id': 'delegates', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_3)

agenticedge_unnamed_4 = AgenticEdge(source=tool_git, target=skill_search, kind=AgenticEdgeKind.IMPLEMENTS)
agenticedge_unnamed_4.layout = {'id': 'implements', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_4)

agenticedge_unnamed_5 = AgenticEdge(source=agenticcomponent_coder, target=agenticcomponent_tester, kind=AgenticEdgeKind.COLLABORATES)
agenticedge_unnamed_5.layout = {'id': 'collab', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_5)

agenticedge_unnamed_6 = AgenticEdge(source=agenticcomponent_tester, target=agenticcomponent_coder, kind=AgenticEdgeKind.COLLABORATES)
agenticedge_unnamed_6.layout = {'id': 'collab-back', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_6)

agenticedge_unnamed_7 = AgenticEdge(source=agenticcomponent_coder, target=tool_git, kind=AgenticEdgeKind.USES, permissions=[permission_repo_write])
agenticedge_unnamed_7.layout = {'id': 'uses', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_7)

agenticedge_unnamed_8 = AgenticEdge(source=agenticcomponent_lead, target=agenticcomponent_coder, kind=AgenticEdgeKind.SUPERVISES)
agenticedge_unnamed_8.layout = {'id': 'supervises', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 1, 'height': 1}, 'path': [], 'source_direction': 'Right', 'target_direction': 'Left', 'isManuallyLayouted': False, 'wme_type': 'ComponentDependency'}
component_model.add_relationship(agenticedge_unnamed_8)

