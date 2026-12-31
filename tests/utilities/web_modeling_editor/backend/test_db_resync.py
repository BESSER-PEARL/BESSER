"""POST /besser_api/reverse/resync: the source read again, merged into the model the user has edited."""

import copy
from pathlib import Path

COUPON_TABLE = "\nCREATE TABLE coupon (id INT PRIMARY KEY, code VARCHAR(10));\n"
IMPORT = "/besser_api/reverse/db-to-domain-model"
RESYNC = "/besser_api/reverse/resync"
SHOP = (Path(__file__).parents[3] / "BUML" / "notations" / "db_to_buml" / "shop_mysql.sql").read_text(encoding="utf-8")


def _import(client, sql=SHOP):
    response = client.post(IMPORT, json={"kind": "ddl", "source": sql, "name": "shop.sql", "modelName": "shop"})
    assert response.status_code == 200, response.text
    return response.json()["model"]


def _resync(client, base, ours, sql):
    response = client.post(RESYNC, json={"kind": "ddl", "source": sql, "name": "shop.sql", "modelName": "shop",
                                         "base": base, "ours": ours})
    assert response.status_code == 200, response.text
    return response.json()


def _find(model, element_id):
    """The dict that holds the name of a class node (its data) or of one of its rows."""
    for node in model["nodes"]:
        if node["id"] == element_id:
            return node["data"]
        for rows in node["data"].values():
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict) and row.get("id") == element_id:
                    return row
    raise KeyError(element_id)


def _names(model):
    return {node["data"]["name"] for node in model["nodes"] if node["type"] == "class"}


def _decorate(model):
    """What the editor adds to every element it opens."""
    for node in model["nodes"]:
        node["data"].update({"code": "", "visibility": "public", "implementationType": "none"})
        for rows in node["data"].values():
            for row in rows if isinstance(rows, list) else []:
                row.update({"code": "", "visibility": "public", "implementationType": "none"})


def test_an_unchanged_source_returns_the_users_diagram_untouched(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _find(ours, "db:table:tag")["name"] = "label_set"
    body = _resync(client, base, ours, SHOP)
    assert body["unchanged"] and body["changes"] == [] and body["conflicts"] == []
    assert _find(body["model"], "db:table:tag")["name"] == "label_set"


def test_a_table_added_to_the_source_arrives_and_the_users_edit_stays(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _find(ours, "db:table:tag")["name"] = "label_set"
    body = _resync(client, base, ours, SHOP + "\nCREATE TABLE coupon (id INT PRIMARY KEY, code VARCHAR(10));\n")
    assert {c["elementId"] for c in body["changes"]} == {
        "db:table:coupon", "db:column:coupon:id", "db:column:coupon:code"}
    assert "coupon" in _names(body["model"])
    assert _find(body["model"], "db:table:tag")["name"] == "label_set"
    assert body["conflicts"] == []


def test_both_sides_changing_the_same_attribute_differently_is_a_conflict_and_the_users_version_is_kept(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _find(ours, "db:column:tag:label")["name"] = "title"
    source = SHOP.replace("label VARCHAR(30) NOT NULL", "label INT NOT NULL", 1)
    assert source != SHOP
    # the source changes the type, the user the name: different fields, so they merge without a conflict
    body = _resync(client, base, ours, source)
    merged = _find(body["model"], "db:column:tag:label")
    assert merged["name"] == "title" and body["conflicts"] == []
    # both change the name
    renamed = copy.deepcopy(base)
    _find(renamed, "db:column:tag:label")["name"] = "caption"
    theirs_ours = copy.deepcopy(base)
    _find(theirs_ours, "db:column:tag:label")["name"] = "title"
    body = _resync(client, renamed, theirs_ours, source)  # base names it caption: the source's name differs from base
    assert [c["elementId"] for c in body["conflicts"]] == ["db:column:tag:label"]
    assert _find(body["model"], "db:column:tag:label")["name"] == "title"


def test_origins_mark_user_edits_manual_and_the_rest_source(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _find(ours, "db:table:tag")["name"] = "label_set"
    body = _resync(client, base, ours, SHOP + COUPON_TABLE)
    assert body["origins"]["db:table:tag"] == "manual"
    assert body["origins"]["db:table:customer"] == "source"


def test_a_table_added_to_the_source_comes_with_its_create_statement(client):
    base = _import(client)
    body = _resync(client, base, copy.deepcopy(base),
                   SHOP + COUPON_TABLE)
    assert 'CREATE TABLE "coupon"' in body["migration"]


def test_the_new_recovery_is_returned_as_the_next_base_not_the_users_diagram(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _find(ours, "db:table:tag")["name"] = "label_set"
    body = _resync(client, base, ours, SHOP + COUPON_TABLE)
    assert "coupon" in _names(body["recovery"])
    assert _find(body["recovery"], "db:table:tag")["name"] == "tag"


def test_defaults_the_editor_adds_on_its_own_are_not_a_manual_edit(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _decorate(ours)
    _find(ours, "db:column:tag:label")["name"] = "label_type"
    body = _resync(client, base, ours, SHOP + COUPON_TABLE)
    assert body["origins"]["db:column:tag:label"] == "manual"
    assert body["origins"]["db:table:customer"] == "source"


def test_a_source_change_reaches_an_element_the_editor_has_decorated_without_a_conflict(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _decorate(ours)
    _find(ours, "db:table:tag").pop("stereotype", None)
    source = SHOP.replace("label VARCHAR(30) NOT NULL", "label INT NOT NULL", 1)
    assert source != SHOP
    body = _resync(client, base, ours, source)
    label = _find(body["model"], "db:column:tag:label")
    assert label["attributeType"] == "int"
    assert label["code"] == "" and label["visibility"] == "public"
    assert body["conflicts"] == []
    assert "db:column:tag:label" in {c["elementId"] for c in body["changes"]}


RESYNC_RECOVERY = "/besser_api/reverse/resync-recovery"


def _resync_recovery(client, base, ours, sql):
    """The re-sync of a source that was read before: the import of ``sql`` stands for the read of the repo."""
    read = client.post(IMPORT, json={"kind": "ddl", "source": sql, "name": "shop.sql", "modelName": "shop"}).json()
    response = client.post(RESYNC_RECOVERY, json={
        "base": base, "ours": ours, "theirs": read["model"], "warnings": read["warnings"], "trace": read["trace"],
        "modelName": "shop"})
    assert response.status_code == 200, response.text
    return response.json()


def test_a_recovery_read_before_merges_as_the_source_read_again(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _find(ours, "db:table:tag")["name"] = "label_set"
    source = SHOP + COUPON_TABLE
    again = _resync(client, base, ours, source)
    before = _resync_recovery(client, base, ours, source)
    for key in ("model", "changes", "conflicts", "unchanged", "origins", "migration", "recovery", "warnings"):
        assert before[key] == again[key], key
    # each read has its own trace ids and times; what the trace holds is the same
    assert len(before["trace"]["operations"]) == len(again["trace"]["operations"])
    assert len(before["trace"]["traceLinks"]) == len(again["trace"]["traceLinks"])
    assert "coupon" in _names(before["model"])
    assert _find(before["model"], "db:table:tag")["name"] == "label_set"


def test_a_recovery_that_changed_nothing_returns_the_users_diagram_and_keeps_the_trace_of_the_read(client):
    base = _import(client)
    ours = copy.deepcopy(base)
    _find(ours, "db:table:tag")["name"] = "label_set"
    body = _resync_recovery(client, base, ours, SHOP)
    assert body["unchanged"] and body["changes"] == []
    assert _find(body["model"], "db:table:tag")["name"] == "label_set"
    assert body["trace"]["operations"], "the trace of the read comes back, to be recorded"



def test_a_resync_returns_both_component_diagrams_of_the_source_as_it_is_now(client):
    base = _import(client)
    body = _resync(client, base, copy.deepcopy(base), SHOP + COUPON_TABLE)
    application = {n["data"]["name"] for n in body["componentDiagram"]["nodes"]}
    assert application == {"shop (8 tables)", "Views (1)", "schema", "engine"}
    pipeline = {n["data"]["name"] for n in body["pipelineDiagram"]["nodes"]}
    assert {"Importer", "Class model (7 entities, 6 associations)"} <= pipeline
    assert body["componentDiagram"]["type"] == body["pipelineDiagram"]["type"] == "ComponentDiagram"
