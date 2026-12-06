"""Team Card generation preserves reported group data without inferring members."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from besser.utilities.web_modeling_editor.backend.routers.generation_router import router
from besser.utilities.web_modeling_editor.backend.services.generation.team_card import generate_team_card, team_card_markdown


def sample():
    return {"groups": [{"id": "g1", "name": "Developers", "description": "", "kind": "development", "size": "15", "startDate": "2024-01-01", "endDate": "", "characteristics": [{"id": "c", "dimension": "language", "aggregation": "observedValues", "values": "English C1, French B2", "populationNote": "survey"}], "participants": []}]}


def test_generation_preserves_aggregate_and_empty_participants():
    card = sample()
    document = generate_team_card("Example", "Project", card)
    assert document["groups"] == card["groups"]
    assert document["groups"] is not card["groups"]
    markdown = team_card_markdown(document)
    assert "English C1, French B2" in markdown
    assert "Population: survey" in markdown
    assert "Governance" not in markdown


def test_endpoint_and_validation():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    payload = {"name": "Example", "description": "", "teamCard": sample()}
    response = client.post('/besser_api/generate-team-card', json=payload)
    assert response.status_code == 200
    assert response.json()["document"]["groups"][0]["size"] == "15"
    payload["teamCard"]["groups"][0]["endDate"] = "2023-01-01"
    response = client.post('/besser_api/generate-team-card', json=payload)
    assert response.status_code == 422
    assert "endDate" in response.json()["detail"]


def test_invalid_group_is_rejected():
    with pytest.raises(ValueError, match="groups"):
        generate_team_card("x", "", {"groups": [None]})


def test_organization_and_participant_details_are_in_both_outputs():
    card = sample()
    card["groups"][0]["organizationIds"] = ["o"]
    card["groups"][0]["details"] = {"locations": "Luxembourg", "averageTenure": "3.5"}
    card["groups"][0]["participants"] = [{"id": "p", "label": "Alice", "roles": "developer", "startDate": "", "endDate": "", "details": {"age": "35", "Language.level": "B2"}}]
    card["groups"].append({"id": "o", "name": "Lab", "description": "", "kind": "organization", "size": "", "startDate": "", "endDate": "", "details": {"countries": "Luxembourg"}, "characteristics": [], "participants": []})
    document = generate_team_card("Example", "", card)
    assert document["groups"] == card["groups"]
    markdown = team_card_markdown(document)
    assert "**Organizations:** Lab" in markdown
    assert "averageTenure" in markdown
    assert "Language.level: B2" in markdown
    assert "countries" in markdown


def test_standalone_participants_are_exported():
    card = {"groups": [], "participants": [{"id": "p", "label": "Reviewer", "roles": "reviewer", "startDate": "", "endDate": "", "details": {"location": "Paris"}}]}
    document = generate_team_card("Example", "", card)
    assert document["participants"] == card["participants"]
    assert "Reviewer" in team_card_markdown(document)
    assert "location: Paris" in team_card_markdown(document)
