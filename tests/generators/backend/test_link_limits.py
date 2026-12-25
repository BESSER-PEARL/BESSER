"""An association end with a most (``0..2``) holds from both sides of the link, on every route that writes one."""

import sqlite3

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import booted, route_failures

MANY, TWO, ONE = Multiplicity(0, "*"), Multiplicity(0, 2), Multiplicity(0, 1)


def _club():
    """A team has at most two players (a foreign key), fans (a table) and sponsors (an association class)."""
    team, player, keeper, fan, sponsor = (Class(name, {Property("name", StringType)} if name != "Keeper" else set())
                                          for name in ("Team", "Player", "Keeper", "Fan", "Sponsor"))
    plays = BinaryAssociation("plays", {Property("team", team, multiplicity=ONE), Property("players", player, multiplicity=TWO)})
    likes = BinaryAssociation("likes", {Property("teams", team, multiplicity=MANY), Property("fans", fan, multiplicity=TWO)})
    funds = BinaryAssociation("funds", {Property("funded", team, multiplicity=MANY),
                                        Property("sponsors", sponsor, multiplicity=TWO)})
    deal = AssociationClass("Deal", {Property("note", StringType, is_optional=True)}, funds)
    leads = BinaryAssociation("leads", {Property("boss", player, multiplicity=ONE), Property("juniors", player, multiplicity=TWO)})
    return DomainModel("Club", types={team, player, keeper, fan, sponsor, deal},
                       associations={plays, likes, funds, leads},
                       generalizations={Generalization(general=player, specific=keeper)})


@pytest.fixture
def client(tmp_path):
    BackendGenerator(_club(), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        for path in ("team", "team", *["player"] * 3, *["fan"] * 3, *["sponsor"] * 3):
            assert client.post(f"/{path}/", json={"name": path}).status_code == 200
        client.folder = tmp_path
        yield client


def _codes(answers):
    return [answer.status_code for answer in answers]


@pytest.mark.parametrize("send", [
    lambda client, n: client.post("/player/", json={"name": "new", "team": 1}),
    lambda client, n: client.post("/keeper/", json={"name": "new", "team": 1}),
    lambda client, n: client.put(f"/player/{n}/", json={"name": "old", "team": 1}),
    lambda client, n: client.post("/player/", json={"name": "new", "boss": 3}),
    lambda client, n: client.post("/player/bulk/", json=[{"name": "new", "team": 1}]),
    lambda client, n: client.put("/team/1/", json={"name": "t", "players": list(range(1, n + 1))}),
    lambda client, n: client.post("/team/", json={"name": "t", "players": list(range(1, n + 1))}),
    lambda client, n: client.post("/fan/", json={"name": "new", "teams": [1]}),
    lambda client, n: client.put(f"/fan/{n}/", json={"name": "old", "teams": [1]}),
    lambda client, n: client.post(f"/team/1/fans/{n}/"),
    lambda client, n: client.post(f"/fan/{n}/teams/1/"),
    lambda client, n: client.put("/team/1/", json={"name": "t", "fans": list(range(1, n + 1))}),
    lambda client, n: client.post("/team/", json={"name": "t", "fans": list(range(1, n + 1))}),
    lambda client, n: client.post("/deal/", json={"funded": 1, "sponsors": n}),
    lambda client, n: client.post(f"/team/1/sponsors/{n}/"),
    lambda client, n: client.post(f"/sponsor/{n}/funded/1/"),
    lambda client, n: client.post("/sponsor/", json={"name": "new", "funded": [1]}),
    lambda client, n: client.put("/team/1/", json={"name": "t", "sponsors": list(range(1, n + 1))}),
])
def test_the_third_link_is_refused_on_every_route(client, send):
    answers = [send(client, n) for n in (1, 2, 3)]
    if answers[0].status_code == 422:  # the bulk route takes no links
        assert "Bulk creation" in answers[0].text
        return
    assert _codes(answers) == [200, 200, 422], [answer.text for answer in answers]
    assert "2" in answers[2].json()["detail"] and "at most" in answers[2].json()["detail"]


def test_a_refused_record_is_not_stored(client):
    for _ in range(3):
        client.post("/player/", json={"name": "new", "team": 1})
    assert client.get("/player/count/").json()["count"] == 5
    assert client.get("/team/1/players/").json()["players_count"] == 2


def test_a_link_can_take_the_place_of_another(client):
    for fans, players in ([1, 2], [1, 2]), ([2, 3], [2, 3]):
        assert client.put("/team/1/", json={"name": "t", "fans": fans, "players": players}).status_code == 200
    assert client.get("/team/1/").json()["fan_ids"] == [2, 3]


def test_a_record_that_has_too_many_links_already_can_be_changed(client):
    """A form sends back the links it loaded, and the answer was 422 whatever was edited."""
    with sqlite3.connect(client.folder / "boot_gate.db") as database:
        database.execute("UPDATE player SET team_id = 1")
        database.executemany("INSERT INTO likes (teams, fans) VALUES (1, ?)", [(1,), (2,), (3,)])
        database.executemany("INSERT INTO deal (funded_id, sponsors_id) VALUES (1, ?)", [(1,), (2,), (3,)])
    database.close()
    links = {"players": [1, 2, 3], "fans": [1, 2, 3], "sponsors": [1, 2, 3]}
    assert client.put("/team/1/", json={"name": "renamed", **links}).status_code == 200
    assert client.get("/team/1/").json()["team"]["name"] == "renamed"
    assert client.put("/player/1/", json={"name": "renamed", "team": 1}).status_code == 200
    # One more is still refused, and one less is not.
    assert client.post("/player/", json={"name": "new", "team": 1}).status_code == 422
    assert client.put("/team/1/", json={"name": "t", "players": [1, 2], "fans": [1]}).status_code == 200


def test_every_route_answers_valid_requests(tmp_path):
    BackendGenerator(_club(), output_dir=str(tmp_path), tests=True).generate()
    assert route_failures(tmp_path) == []


def test_a_model_without_such_an_end_has_no_check(tmp_path):
    team, fan = Class("Team"), Class("Fan")
    likes = BinaryAssociation("likes", {Property("teams", team, multiplicity=MANY), Property("fans", fan, multiplicity=MANY)})
    BackendGenerator(DomainModel("Club", types={team, fan}, associations={likes}), output_dir=str(tmp_path)).generate()
    assert "LINK_LIMITS" not in (tmp_path / "database.py").read_text(encoding="utf-8")
