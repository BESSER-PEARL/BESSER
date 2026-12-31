"""POST /besser_api/reverse/application-view: View B after generation, compared with the plan of View A."""

from pathlib import Path

IMPORT = "/besser_api/reverse/db-to-domain-model"
VIEW = "/besser_api/reverse/application-view"
SIMPLE = (Path(__file__).parents[3] / "BUML" / "notations" / "db_to_buml" / "simple_library.sql").read_text(
    encoding="utf-8")


def _imported(client, generators):
    response = client.post(IMPORT, json={"kind": "ddl", "source": SIMPLE, "modelName": "library",
                                         "generators": generators})
    assert response.status_code == 200, response.text
    return response.json()


def _view(client, imported, generated, **extra):
    response = client.post(VIEW, json={"diagram": imported["model"], "title": "library", "vendorFeatures": [
        "AUTO_INCREMENT"], "generated": generated, "pipelineDiagram": imported["pipelineDiagram"], **extra})
    assert response.status_code == 200, response.text
    return response.json()


def _nodes(body):
    return {n["data"]["name"]: n for n in body["componentDiagram"]["nodes"]}


def test_what_ran_becomes_the_parts_of_the_application_and_matches_the_plan(client):
    body = _view(client, _imported(client, ["sql", "backend", "web_app"]), ["sql", "backend", "web_app"])
    nodes = _nodes(body)
    assert {"Frontend", "Backend", "Pages (3 entities)", "REST routes (3 entities)", "library (3 tables)"} <= set(nodes)
    assert nodes["REST routes (3 entities)"]["data"]["tags"]["generated_by"] == "WebAppGenerator"  # the newest writer
    assert body["comparison"] == {"planned": ["BackendGenerator", "SQLGenerator", "WebAppGenerator"],
                                  "actual": ["BackendGenerator", "SQLGenerator", "WebAppGenerator"],
                                  "missing": [], "extra": [], "ok": True}
    interfaces = {e["data"].get("name") for e in body["componentDiagram"]["edges"]}
    assert "ComponentProvidedInterface" in {e["type"] for e in body["componentDiagram"]["edges"]} and interfaces


def test_a_planned_output_that_did_not_run_and_one_nobody_planned_are_reported(client):
    body = _view(client, _imported(client, ["sql", "backend"]), ["sql", "web_app"])
    assert body["comparison"]["missing"] == ["BackendGenerator"]
    assert body["comparison"]["extra"] == ["WebAppGenerator"] and not body["comparison"]["ok"]


def test_without_the_pipeline_there_is_nothing_to_compare(client):
    imported = _imported(client, [])
    response = client.post(VIEW, json={"diagram": imported["model"], "generated": ["backend"]})
    assert response.status_code == 200 and response.json()["comparison"] is None


def test_an_external_consumer_is_added_and_the_detail_flag_is_honoured(client):
    body = _view(client, _imported(client, ["backend"]), ["backend"], external=["Mobile app"], componentDetail="expanded")
    assert _nodes(body)["Mobile app"]["data"]["stereotype"] == "external"


def test_an_unknown_generator_or_an_unreadable_diagram_is_a_400(client):
    imported = _imported(client, [])
    assert client.post(VIEW, json={"diagram": imported["model"], "generated": ["nope"]}).status_code == 400
    assert client.post(VIEW, json={"diagram": {"nodes": [{"id": 1}], "edges": []}, "generated": []}).status_code == 400


RICH = (Path(__file__).parents[3] / "BUML" / "notations" / "db_to_buml" / "rich_library.sql").read_text(encoding="utf-8")


def _database_node(body):
    return next(n["data"] for n in body["componentDiagram"]["nodes"] if n["data"].get("stereotype", "").startswith("imported"))


def test_the_database_of_both_views_names_what_the_pipeline_lost_and_changed(client):
    imported = client.post(IMPORT, json={"kind": "ddl", "source": RICH, "modelName": "library", "generators": ["sql"]}).json()
    at_import = _database_node(imported)
    assert any(item.startswith("CHECK") for item in at_import["tags"]["lost_features"])
    assert any(item.startswith("UNSIGNED") for item in at_import["tags"]["transformed_features"])
    assert {"lost_features", "transformed_features"} <= set(at_import["shownTags"])
    body = _view(client, imported, ["sql"], lostFeatures=at_import["tags"]["lost_features"],
                 transformedFeatures=at_import["tags"]["transformed_features"])
    after = _database_node(body)
    assert after["tags"]["lost_features"] == at_import["tags"]["lost_features"]
    assert after["tags"]["transformed_features"] == at_import["tags"]["transformed_features"]
    plain = _database_node(_view(client, imported, ["sql"]))  # nothing sent, nothing shown
    assert "lost_features" not in plain["tags"]


def test_the_views_triggers_and_procedures_of_the_source_survive_a_generation(client):
    imported = client.post(IMPORT, json={"kind": "ddl", "source": RICH, "modelName": "library", "generators": ["sql"]}).json()
    at_import = _database_node(imported)
    assert at_import["tags"]["skipped_constructs"] == ["VIEW x1", "TRIGGER x1", "PROCEDURE x1"]
    body = _view(client, imported, ["sql"], views=1, triggers=1, procedures=1)  # a class model cannot say them
    after = _database_node(body)
    assert after["tags"]["skipped_constructs"] == at_import["tags"]["skipped_constructs"]
    assert {"Views (1)", "Triggers (1)", "Procedures (1)"} <= set(_nodes(body))
    assert _database_node(_view(client, imported, ["sql"]))["tags"]["skipped_constructs"] == []


def test_every_generator_the_editor_offers_for_a_class_diagram_is_accepted(client):
    """The editor sends the id of whichever generator ran; the ones that add no part to the application are not an error."""
    imported = _imported(client, [])
    ids = ["python", "java", "pydantic", "test_case", "django", "spring", "backend", "web_app", "sqlalchemy", "sql",
           "supabase", "jsonschema", "jsonobject", "agent", "alloy"]
    body = _view(client, imported, ids)
    assert body["componentDiagram"]["nodes"]
