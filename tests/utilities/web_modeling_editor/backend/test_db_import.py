"""POST /besser_api/reverse/db-to-domain-model: a model recovered from a .sql dump or a live database."""

import sqlite3
from pathlib import Path

from besser.BUML.notations.db_to_buml import db_to_buml
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    class_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_assessment import EDITOR_CARRIES
from besser.utilities.web_modeling_editor.backend.settings import get_settings

URL = "/besser_api/reverse/db-to-domain-model"
SHOP = (Path(__file__).parents[3] / "BUML" / "notations" / "db_to_buml" / "shop_mysql.sql").read_text(encoding="utf-8")


def _classes(response):
    return {n["data"]["name"] for n in response.json()["model"]["nodes"] if n.get("type") == "class"}


def test_a_dump_gives_a_class_diagram_and_its_deviations(client):
    response = client.post(URL, json={"kind": "ddl", "source": SHOP, "name": "shop_mysql.sql", "modelName": "shop"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["diagramType"] == "ClassDiagram" and body["title"] == "shop"
    assert {"customer", "order", "product"} <= _classes(response)
    kinds = {w["code"] for w in body["warnings"]}
    assert {"view", "type_detail"} <= kinds
    view = next(w for w in body["warnings"] if w["code"] == "view")
    assert view["object"] == "vip_customer" and view["line"] == 58
    assert view["limit"] == "model"
    by_object = {(w["code"], w["object"]): w["limit"] for w in body["warnings"]}
    assert by_object[("comment", "customer.name")] == "generator"
    assert by_object[("unique", "customer.unique(email)")] is None


def test_a_dump_that_is_not_sql_is_a_400(client):
    response = client.post(URL, json={"kind": "ddl", "source": "CREATE TABLE ("})
    assert response.status_code == 400 and "could not be parsed" in response.text


def test_a_live_import_is_refused_unless_the_server_allows_it(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "db_import_allow_live", False)
    response = client.post(URL, json={"kind": "live", "source": "mysql+pymysql://u:secret@db.example/shop"})
    assert response.status_code == 400 and "BESSER_DB_IMPORT_ALLOW_LIVE" in response.text
    assert "secret" not in response.text


def test_a_live_import_never_reads_a_file_or_an_environment_variable_of_the_server(client, monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "db_import_allow_live", True)
    path = tmp_path / "shop.db"
    sqlite3.connect(path).executescript("CREATE TABLE a (id INTEGER PRIMARY KEY);")
    for source in (str(path), f"sqlite:///{path}", "env:HOME"):
        response = client.post(URL, json={"kind": "live", "source": source})
        assert response.status_code == 400 and "URL of a database server" in response.text, source


def test_a_failed_connection_does_not_echo_the_url(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "db_import_allow_live", True)
    response = client.post(URL, json={"kind": "live", "source": "mysql+pymysql://u:hunter2@127.0.0.1:1/shop"})
    assert response.status_code == 400 and "hunter2" not in response.text


def test_the_response_carries_the_trace_of_the_recovery(client):
    body = client.post(URL, json={"kind": "ddl", "source": SHOP, "name": "shop_mysql.sql", "modelName": "shop"}).json()
    trace = body["trace"]
    assert [op["type"] for op in trace["operations"]] == ["ModelExtraction"]
    assert trace["traceLinks"]
    assert all(link["evidence"][0]["type"] == "RuleEvidence" for link in trace["traceLinks"])
    # every recovered attribute is linked from the database column it came from
    targets = {a["id"]: a["elementId"] for a in trace["artifacts"] if "elementId" in a}
    linked = {targets[link["targetId"]] for link in trace["traceLinks"]}
    assert "db:column:customer:email" in linked
    members = {row["id"] for node in body["model"]["nodes"] for row in node["data"].get("attributes", [])}
    assert "db:column:customer:email" in members


def _names(diagram):
    return {n["data"]["name"] for n in diagram["nodes"]}


def test_a_dump_also_gives_the_pipeline_and_the_database_of_the_application(client):
    body = client.post(URL, json={"kind": "ddl", "source": SHOP, "modelName": "shop"}).json()
    application, pipeline = body["componentDiagram"], body["pipelineDiagram"]
    assert application["type"] == pipeline["type"] == "ComponentDiagram"
    assert _names(application) == {"shop (7 tables)", "Views (1)", "schema", "engine"}  # no generator ran: the database alone
    nodes = {n["id"]: n for n in application["nodes"]}
    assert nodes["db:component:database"]["data"]["stereotype"] == "imported mysql"  # the editor joins the tokens of a header
    assert nodes["db:component:database"]["data"]["shownTags"][:2] == ["source", "dialect"]
    assert "AUTO_INCREMENT" in nodes["db:component:database"]["data"]["tags"]["vendor_features"]
    names = _names(pipeline)
    assert "Importer" in names and "SQLGenerator" in names and "Class model (6 entities, 6 associations)" in names
    assert not {"SQL schema", "Backend application"} & names  # nothing is used, so nothing is planned
    again = client.post(URL, json={"kind": "ddl", "source": SHOP, "modelName": "shop"}).json()
    assert sorted(nodes) == sorted(n["id"] for n in again["componentDiagram"]["nodes"])


def test_view_a_names_every_part_with_the_status_the_import_gives_it(client):
    body = client.post(URL, json={"kind": "ddl", "source": SHOP, "modelName": "shop"}).json()
    nodes = {n["data"]["name"]: n["data"] for n in body["pipelineDiagram"]["nodes"]}
    # UNSIGNED and VIEW were lost before the editor flow: it is judged on what reached it, and lists the rest
    assert nodes["Editor import flow"]["stereotype"] == "used compatible"
    assert "UNSIGNED" in nodes["Editor import flow"]["tags"]["not_reached"]
    assert "evidence" not in nodes["Editor import flow"]["tags"]
    # a generator that includes others is judged on its own files, and says which generators it uses
    assert nodes["BackendGenerator"]["tags"]["uses"] == ["SQLAlchemyGenerator", "PydanticGenerator", "RESTAPIGenerator"]
    assert nodes["WebAppGenerator"]["tags"]["uses"] == ["BackendGenerator"]
    assert nodes["PydanticGenerator"]["stereotype"] == "requires update"  # the one that writes the file owns the loss
    assert nodes["BackendGenerator"]["stereotype"] == nodes["WebAppGenerator"]["stereotype"] == "includes others"
    assert "include other generators" in nodes["SQL-path generators (6)"]["tags"]["reason"]  # not counted as gaps
    assert "untested" not in nodes["SQL-path generators (6)"]["tags"]["reason"]
    assert "not proven" not in nodes["BackendGenerator"]["tags"]["reason"]  # a composite proves no feature itself
    assert nodes["Importer"]["stereotype"] == "used compatible" and nodes["Importer"]["tags"]["reason"]  # it holds defaults
    assert nodes["SQLGenerator"]["stereotype"] == "requires update" and "ENUM" in nodes["SQLGenerator"]["tags"]["reason"]
    assert nodes["Editor import flow"]["tags"]["route"] == "POST /besser_api/reverse/db-to-domain-model"
    assert nodes["Traceability"]["stereotype"].startswith("used ")


def test_the_generators_the_user_means_to_run_get_a_planned_output(client):
    body = client.post(URL, json={"kind": "ddl", "source": SHOP, "generators": ["sql", "backend"]}).json()
    planned = {n["data"]["name"] for n in body["pipelineDiagram"]["nodes"] if n["data"].get("stereotype") == "planned"}
    assert planned == {"SQL schema", "Backend application"}


def test_an_unknown_generator_is_a_400(client):
    response = client.post(URL, json={"kind": "ddl", "source": SHOP, "generators": ["nope"]})
    assert response.status_code == 400 and "nope" in response.text


def test_the_expanded_detail_splits_the_database_by_foreign_key_cluster(client):
    spokes = [f"CREATE TABLE a{i} (id INT PRIMARY KEY, hub INT, FOREIGN KEY (hub) REFERENCES hub_a(id));"
              for i in range(3)]
    tables = ";\n".join(["CREATE TABLE hub_a (id INT PRIMARY KEY);", "CREATE TABLE hub_b (id INT PRIMARY KEY);", *spokes])
    body = client.post(URL, json={"kind": "ddl", "source": tables, "componentDetail": "expanded"}).json()
    assert {"hub_a cluster (4 tables)", "hub_b cluster (1 table)"} <= _names(body["componentDiagram"])
    assert not any("cluster" in name for name in _names(
        client.post(URL, json={"kind": "ddl", "source": tables}).json()["componentDiagram"]))


def test_the_editor_flow_carries_what_it_is_declared_to_carry():
    """Every feature of ``EDITOR_CARRIES`` survives the editor's JSON (model -> JSON -> model) unchanged, so the
    declaration is the result of a run. UNSIGNED, views, triggers and procedures are not in the model, so no flow
    could carry them."""
    here = Path(__file__).parents[3] / "BUML" / "notations" / "db_to_buml"
    carried = set()
    for name in ("simple_library", "rich_library"):
        result = db_to_buml((here / f"{name}.sql").read_text(encoding="utf-8"), kind="ddl", dialect="mysql")
        back = process_class_diagram({"title": name, "model": class_buml_to_json(result.model)})

        def shape(model):
            return ({(c.name, a.name, a.type.name, a.is_id, a.is_optional) for c in model.get_classes() for a in c.attributes},
                    {(e.name, tuple(sorted(lit.name for lit in e.literals))) for e in model.get_enumerations()},
                    {(c.name, c.expression) for c in model.constraints})

        assert shape(result.model) == shape(back)
        attributes, enums, constraints = shape(back)
        carried |= {feature for feature, held in (("AUTO_INCREMENT", any(a[3] for a in attributes)), ("ENUM", enums),
                                                   ("CHECK", constraints)) if held}
    assert carried == EDITOR_CARRIES
