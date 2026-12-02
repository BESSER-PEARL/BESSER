"""Every place that lists a personalization language reads the one table."""

from besser.utilities.web_modeling_editor.backend.constants.personalization_languages import (
    PERSONALIZATION_LANGUAGE_CODES,
    PERSONALIZATION_LANGUAGES,
)
from besser.utilities.web_modeling_editor.backend.services.utils.agent_config_manual_mapping_utils import (
    LANGUAGE_CODE_TO_NAME,
)
from besser.utilities.web_modeling_editor.backend.services.utils.agent_config_recommendation_utils import (
    RECOMMENDATION_ALLOWED_VALUES,
)
from besser.utilities.web_modeling_editor.backend.services.utils.gui_personalization_utils import GUI_LANGUAGES


def test_agent_gui_and_recommendations_offer_the_same_languages():
    assert tuple(RECOMMENDATION_ALLOWED_VALUES["agentLanguage"]) == PERSONALIZATION_LANGUAGES == GUI_LANGUAGES
    assert "italian" in PERSONALIZATION_LANGUAGES


def test_every_language_has_a_code_and_can_be_read_back_from_it():
    for name, code in PERSONALIZATION_LANGUAGE_CODES.items():
        assert LANGUAGE_CODE_TO_NAME[code] == name
