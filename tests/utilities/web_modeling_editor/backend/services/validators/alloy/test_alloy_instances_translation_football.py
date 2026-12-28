"""Translation of Alloy instances (XML) of the football model into B-UML object models.

The instances in ``alloy_instances/football`` were generated from ``football_model`` with
``AlloySolver.generate_object_models_to_files(scope=3, num_models=30)``: they are the solutions 1, 2 and 6.
All its associations are navigable from one end only, but the links of the object models have both ends.
"""
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.services.validators.alloy import AlloySolver
from tests.generators.alloy.BUML_football_model import football_model  # noqa: F401
from tests.utilities.web_modeling_editor.backend.services.validators.alloy.utils_alloy_solver import needs_alloy

# Creating an AlloySolver needs JAVA_HOME and BESSER_ALLOY_JAR
pytestmark = needs_alloy

INSTANCES_DIR = Path(__file__).parent / "alloy_instances" / "football"


@pytest.fixture
def object_models(football_model, tmp_path):  # noqa: F811
    """The object models of the saved instances, converted with the specification they were generated from."""
    solver = AlloySolver(football_model, output_dir=str(tmp_path))
    solver.generate_specification(scope=3)
    xml_files = [str(INSTANCES_DIR / f"instance_{i}.xml") for i in range(3)]
    return solver._instances_to_object_models(xml_files)


def test_one_object_model_per_instance(object_models):
    assert len(object_models) == 3
    assert object_models[0].name == "Object_Diagram_0"
    assert object_models[1].name == "Object_Diagram_1"
    assert object_models[2].name == "Object_Diagram_2"


def test_two_players_and_a_goalkeeper(object_models):
    object_model = object_models[0]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 11
    assert len(object_model.links) == 15

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    country_0 = objects["Country_0"]
    team_0 = objects["Team_0"]
    team_1 = objects["Team_1"]
    team_2 = objects["Team_2"]
    player_0 = objects["Player_0"]
    player_1 = objects["Player_1"]
    goalkeeper_0 = objects["GoalKeeper_0"]
    championship_0 = objects["Championship_0"]
    match_0 = objects["Match_0"]
    fan_0 = objects["Fan_0"]
    fan_1 = objects["Fan_1"]
    assert country_0.classifier.name == "Country"
    assert team_0.classifier.name == "Team"
    assert team_1.classifier.name == "Team"
    assert team_2.classifier.name == "Team"
    assert player_0.classifier.name == "Player"
    assert player_1.classifier.name == "Player"
    assert goalkeeper_0.classifier.name == "GoalKeeper"
    assert championship_0.classifier.name == "Championship"
    assert match_0.classifier.name == "Match"
    assert fan_0.classifier.name == "Fan"
    assert fan_1.classifier.name == "Fan"

    # Country attributes
    assert len(country_0.slots) == 2
    assert country_0.name == "str1"
    assert country_0.isoCode == "str0"

    # Team attributes
    assert len(team_0.slots) == 2
    assert team_0.name == "str2"
    assert team_0.foundationYear == 7

    assert len(team_1.slots) == 2
    assert team_1.name == "str2"
    assert team_1.foundationYear == 2

    assert len(team_2.slots) == 2
    assert team_2.name == "str1"
    assert team_2.foundationYear == 7

    # Player attributes
    assert len(player_0.slots) == 3
    assert player_0.name == "str2"
    assert player_0.age == 6
    assert player_0.position.name == "MIDFIELDER"

    assert len(player_1.slots) == 3
    assert player_1.name == "str2"
    assert player_1.age == 4
    assert player_1.position.name == "MIDFIELDER"

    # GoalKeeper attributes
    assert len(goalkeeper_0.slots) == 4
    assert goalkeeper_0.name == "str1"
    assert goalkeeper_0.age == 5
    assert goalkeeper_0.position.name == "MIDFIELDER"
    assert goalkeeper_0.penaltySaves == 7

    # Championship attributes
    assert len(championship_0.slots) == 2
    assert championship_0.name == "str2"
    assert championship_0.year == 4

    # Match attributes
    assert len(match_0.slots) == 2
    assert match_0.homeGoals == 7
    assert match_0.awayGoals == 5

    # Fan attributes
    assert len(fan_0.slots) == 1
    assert fan_0.name == "str0"

    assert len(fan_1.slots) == 1
    assert fan_1.name == "str1"

    # Team.country field
    assert team_0.country == country_0
    assert team_1.country == country_0
    assert team_2.country == country_0

    # Country.teams field
    assert len(country_0.teams) == 3
    assert team_0 in country_0.teams
    assert team_1 in country_0.teams
    assert team_2 in country_0.teams

    # Championship.matches field
    assert championship_0.matches == match_0

    # Match.championship field
    assert match_0.championship == championship_0

    # Match.homeTeam field
    assert match_0.homeTeam == team_2

    # Team.homeMatches field
    assert team_2.homeMatches == match_0

    # Match.awayTeam field
    assert match_0.awayTeam == team_2

    # Team.awayMatches field
    assert team_2.awayMatches == match_0

    # Team.players field
    assert len(team_1.players) == 2
    assert player_0 in team_1.players
    assert goalkeeper_0 in team_1.players
    assert team_2.players == player_1

    # Player.team field
    assert player_0.team == team_1
    assert player_1.team == team_2
    assert goalkeeper_0.team == team_1

    # Fan.favoriteTeams field
    assert len(fan_0.favoriteTeams) == 2
    assert team_1 in fan_0.favoriteTeams
    assert team_2 in fan_0.favoriteTeams
    assert len(fan_1.favoriteTeams) == 2
    assert team_0 in fan_1.favoriteTeams
    assert team_2 in fan_1.favoriteTeams

    # Team.fans field
    assert team_0.fans == fan_1
    assert team_1.fans == fan_0
    assert len(team_2.fans) == 2
    assert fan_0 in team_2.fans
    assert fan_1 in team_2.fans

    # Fan.birthCountry field
    assert fan_0.birthCountry == country_0
    assert fan_1.birthCountry == country_0

    # Country.fansBorn field
    assert len(country_0.fansBorn) == 2
    assert fan_0 in country_0.fansBorn
    assert fan_1 in country_0.fansBorn


def test_two_championships_and_different_home_and_away_teams(object_models):
    object_model = object_models[1]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 13
    assert len(object_model.links) == 17

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    country_0 = objects["Country_0"]
    country_1 = objects["Country_1"]
    team_0 = objects["Team_0"]
    team_1 = objects["Team_1"]
    team_2 = objects["Team_2"]
    goalkeeper_0 = objects["GoalKeeper_0"]
    goalkeeper_1 = objects["GoalKeeper_1"]
    championship_0 = objects["Championship_0"]
    championship_1 = objects["Championship_1"]
    match_0 = objects["Match_0"]
    match_1 = objects["Match_1"]
    match_2 = objects["Match_2"]
    fan_0 = objects["Fan_0"]
    assert country_0.classifier.name == "Country"
    assert country_1.classifier.name == "Country"
    assert team_0.classifier.name == "Team"
    assert team_1.classifier.name == "Team"
    assert team_2.classifier.name == "Team"
    assert goalkeeper_0.classifier.name == "GoalKeeper"
    assert goalkeeper_1.classifier.name == "GoalKeeper"
    assert championship_0.classifier.name == "Championship"
    assert championship_1.classifier.name == "Championship"
    assert match_0.classifier.name == "Match"
    assert match_1.classifier.name == "Match"
    assert match_2.classifier.name == "Match"
    assert fan_0.classifier.name == "Fan"

    # Country attributes
    assert len(country_0.slots) == 2
    assert country_0.name == "str2"
    assert country_0.isoCode == "str2"

    assert len(country_1.slots) == 2
    assert country_1.name == "str0"
    assert country_1.isoCode == "str0"

    # Team attributes
    assert len(team_0.slots) == 2
    assert team_0.name == "str2"
    assert team_0.foundationYear == 4

    assert len(team_1.slots) == 2
    assert team_1.name == "str0"
    assert team_1.foundationYear == 6

    assert len(team_2.slots) == 2
    assert team_2.name == "str2"
    assert team_2.foundationYear == 5

    # GoalKeeper attributes
    assert len(goalkeeper_0.slots) == 4
    assert goalkeeper_0.name == "str2"
    assert goalkeeper_0.age == 5
    assert goalkeeper_0.position.name == "DEFENDER"
    assert goalkeeper_0.penaltySaves == 6

    assert len(goalkeeper_1.slots) == 4
    assert goalkeeper_1.name == "str2"
    assert goalkeeper_1.age == 6
    assert goalkeeper_1.position.name == "DEFENDER"
    assert goalkeeper_1.penaltySaves == 7

    # Championship attributes
    assert len(championship_0.slots) == 2
    assert championship_0.name == "str1"
    assert championship_0.year == 6

    assert len(championship_1.slots) == 2
    assert championship_1.name == "str2"
    assert championship_1.year == 5

    # Match attributes
    assert len(match_0.slots) == 2
    assert match_0.homeGoals == 7
    assert match_0.awayGoals == 6

    assert len(match_1.slots) == 2
    assert match_1.homeGoals == 7
    assert match_1.awayGoals == -8

    assert len(match_2.slots) == 2
    assert match_2.homeGoals == 5
    assert match_2.awayGoals == 5

    # Fan attributes
    assert len(fan_0.slots) == 1
    assert fan_0.name == "str2"

    # Team.country field
    assert team_0.country == country_1
    assert team_1.country == country_0
    assert team_2.country == country_1

    # Country.teams field
    assert country_0.teams == team_1
    assert len(country_1.teams) == 2
    assert team_0 in country_1.teams
    assert team_2 in country_1.teams

    # Championship.matches field
    assert championship_0.matches == match_2
    assert len(championship_1.matches) == 2
    assert match_0 in championship_1.matches
    assert match_1 in championship_1.matches

    # Match.championship field
    assert match_0.championship == championship_1
    assert match_1.championship == championship_1
    assert match_2.championship == championship_0

    # Match.homeTeam field
    assert match_0.homeTeam == team_0
    assert match_1.homeTeam == team_0
    assert match_2.homeTeam == team_1

    # Team.homeMatches field
    assert len(team_0.homeMatches) == 2
    assert match_0 in team_0.homeMatches
    assert match_1 in team_0.homeMatches
    assert team_1.homeMatches == match_2

    # Match.awayTeam field
    assert match_0.awayTeam == team_0
    assert match_1.awayTeam == team_0
    assert match_2.awayTeam == team_2

    # Team.awayMatches field
    assert len(team_0.awayMatches) == 2
    assert match_0 in team_0.awayMatches
    assert match_1 in team_0.awayMatches
    assert team_2.awayMatches == match_2

    # Team.players field
    assert team_1.players == goalkeeper_0
    assert team_2.players == goalkeeper_1

    # Player.team field
    assert goalkeeper_0.team == team_1
    assert goalkeeper_1.team == team_2

    # Fan.favoriteTeams field
    assert len(fan_0.favoriteTeams) == 2
    assert team_1 in fan_0.favoriteTeams
    assert team_2 in fan_0.favoriteTeams

    # Team.fans field
    assert team_1.fans == fan_0
    assert team_2.fans == fan_0

    # Fan.birthCountry field
    assert fan_0.birthCountry == country_0

    # Country.fansBorn field
    assert country_0.fansBorn == fan_0


def test_fans_of_two_and_of_three_teams(object_models):
    object_model = object_models[2]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 15
    assert len(object_model.links) == 24

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    country_0 = objects["Country_0"]
    country_1 = objects["Country_1"]
    country_2 = objects["Country_2"]
    team_0 = objects["Team_0"]
    team_1 = objects["Team_1"]
    team_2 = objects["Team_2"]
    goalkeeper_0 = objects["GoalKeeper_0"]
    championship_0 = objects["Championship_0"]
    championship_1 = objects["Championship_1"]
    match_0 = objects["Match_0"]
    match_1 = objects["Match_1"]
    match_2 = objects["Match_2"]
    fan_0 = objects["Fan_0"]
    fan_1 = objects["Fan_1"]
    fan_2 = objects["Fan_2"]
    assert country_0.classifier.name == "Country"
    assert country_1.classifier.name == "Country"
    assert country_2.classifier.name == "Country"
    assert team_0.classifier.name == "Team"
    assert team_1.classifier.name == "Team"
    assert team_2.classifier.name == "Team"
    assert goalkeeper_0.classifier.name == "GoalKeeper"
    assert championship_0.classifier.name == "Championship"
    assert championship_1.classifier.name == "Championship"
    assert match_0.classifier.name == "Match"
    assert match_1.classifier.name == "Match"
    assert match_2.classifier.name == "Match"
    assert fan_0.classifier.name == "Fan"
    assert fan_1.classifier.name == "Fan"
    assert fan_2.classifier.name == "Fan"

    # Country attributes
    assert len(country_0.slots) == 2
    assert country_0.name == "str1"
    assert country_0.isoCode == "str1"

    assert len(country_1.slots) == 2
    assert country_1.name == "str2"
    assert country_1.isoCode == "str0"

    assert len(country_2.slots) == 2
    assert country_2.name == "str0"
    assert country_2.isoCode == "str0"

    # Team attributes
    assert len(team_0.slots) == 2
    assert team_0.name == "str2"
    assert team_0.foundationYear == 7

    assert len(team_1.slots) == 2
    assert team_1.name == "str2"
    assert team_1.foundationYear == 5

    assert len(team_2.slots) == 2
    assert team_2.name == "str2"
    assert team_2.foundationYear == 6

    # GoalKeeper attributes
    assert len(goalkeeper_0.slots) == 4
    assert goalkeeper_0.name == "str2"
    assert goalkeeper_0.age == 6
    assert goalkeeper_0.position.name == "MIDFIELDER"
    assert goalkeeper_0.penaltySaves == 7

    # Championship attributes
    assert len(championship_0.slots) == 2
    assert championship_0.name == "str2"
    assert championship_0.year == 6

    assert len(championship_1.slots) == 2
    assert championship_1.name == "str1"
    assert championship_1.year == 5

    # Match attributes
    assert len(match_0.slots) == 2
    assert match_0.homeGoals == 7
    assert match_0.awayGoals == 6

    assert len(match_1.slots) == 2
    assert match_1.homeGoals == 7
    assert match_1.awayGoals == -6

    assert len(match_2.slots) == 2
    assert match_2.homeGoals == 7
    assert match_2.awayGoals == -7

    # Fan attributes
    assert len(fan_0.slots) == 1
    assert fan_0.name == "str2"

    assert len(fan_1.slots) == 1
    assert fan_1.name == "str1"

    assert len(fan_2.slots) == 1
    assert fan_2.name == "str0"

    # Team.country field
    assert team_0.country == country_1
    assert team_1.country == country_2
    assert team_2.country == country_0

    # Country.teams field
    assert country_0.teams == team_2
    assert country_1.teams == team_0
    assert country_2.teams == team_1

    # Championship.matches field
    assert len(championship_0.matches) == 2
    assert match_1 in championship_0.matches
    assert match_2 in championship_0.matches
    assert championship_1.matches == match_0

    # Match.championship field
    assert match_0.championship == championship_1
    assert match_1.championship == championship_0
    assert match_2.championship == championship_0

    # Match.homeTeam field
    assert match_0.homeTeam == team_0
    assert match_1.homeTeam == team_0
    assert match_2.homeTeam == team_0

    # Team.homeMatches field
    assert len(team_0.homeMatches) == 3
    assert match_0 in team_0.homeMatches
    assert match_1 in team_0.homeMatches
    assert match_2 in team_0.homeMatches

    # Match.awayTeam field
    assert match_0.awayTeam == team_0
    assert match_1.awayTeam == team_0
    assert match_2.awayTeam == team_0

    # Team.awayMatches field
    assert len(team_0.awayMatches) == 3
    assert match_0 in team_0.awayMatches
    assert match_1 in team_0.awayMatches
    assert match_2 in team_0.awayMatches

    # Team.players field
    assert team_1.players == goalkeeper_0

    # Player.team field
    assert goalkeeper_0.team == team_1

    # Fan.favoriteTeams field
    assert len(fan_0.favoriteTeams) == 2
    assert team_1 in fan_0.favoriteTeams
    assert team_2 in fan_0.favoriteTeams
    assert len(fan_1.favoriteTeams) == 3
    assert team_0 in fan_1.favoriteTeams
    assert team_1 in fan_1.favoriteTeams
    assert team_2 in fan_1.favoriteTeams
    assert len(fan_2.favoriteTeams) == 3
    assert team_0 in fan_2.favoriteTeams
    assert team_1 in fan_2.favoriteTeams
    assert team_2 in fan_2.favoriteTeams

    # Team.fans field
    assert len(team_0.fans) == 2
    assert fan_1 in team_0.fans
    assert fan_2 in team_0.fans
    assert len(team_1.fans) == 3
    assert fan_0 in team_1.fans
    assert fan_1 in team_1.fans
    assert fan_2 in team_1.fans
    assert len(team_2.fans) == 3
    assert fan_0 in team_2.fans
    assert fan_1 in team_2.fans
    assert fan_2 in team_2.fans

    # Fan.birthCountry field
    assert fan_0.birthCountry == country_1
    assert fan_1.birthCountry == country_1
    assert fan_2.birthCountry == country_1

    # Country.fansBorn field
    assert len(country_1.fansBorn) == 3
    assert fan_0 in country_1.fansBorn
    assert fan_1 in country_1.fansBorn
    assert fan_2 in country_1.fansBorn
