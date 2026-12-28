"""What a person draws in a class diagram means the same in the code of every generator.

Each cell of the table generates a small model that uses one concept, loads or starts the result and asks it what the
concept means (``concepts.py``), through the adapter of the generator (``apps/``). ``support.py`` lists what a
generator does not do: a cell fails when a listed gap is closed as well as when a new one opens, so the list, and the
documentation page made from it, stay true.
"""

from pathlib import Path

import pytest

from tests.generators.conformance import support
from tests.generators.conformance.app import NotMeaningful, Refused
from tests.generators.conformance.apps import APPS
from tests.generators.conformance.concepts import CONCEPTS

ROOT = Path(__file__).parents[3]


@pytest.mark.parametrize("concept", CONCEPTS)
@pytest.mark.parametrize("generator", APPS)
def test_concept(generator, concept, tmp_path):
    if (generator, concept) in support.REFUSED:
        with pytest.raises(support.REFUSED[generator, concept]):
            with APPS[generator].running(CONCEPTS[concept].model(), tmp_path):
                pass
        return
    answers = {}
    with APPS[generator].running(CONCEPTS[concept].model(), tmp_path) as app:
        for check in CONCEPTS[concept].meaning:
            try:
                answers[check.__name__] = bool(check(app))
            except NotMeaningful:
                pass
            except Refused:  # what the model allows was not accepted
                answers[check.__name__] = False
    assert {name for name, holds in answers.items() if not holds} == support.gaps(generator, concept)
    assert (not answers) == ((generator, concept) in support.NOT_ASKED)


def test_the_list_of_gaps_names_what_exists():
    for generator, concept in [*support.REFUSED, *support.NOT_ASKED, *(
            (generator, gap.concept) for gap in support.GAPS for generator in gap.generators)]:
        assert generator in APPS and concept in CONCEPTS
    for gap in support.GAPS:
        assert set(gap.checks) <= {check.__name__ for check in CONCEPTS[gap.concept].meaning}, gap.concept
    assert {concept for _, _, concepts in support.TITLES for concept in concepts} == set(CONCEPTS)


def test_the_documentation_page_is_up_to_date():
    """Write it again with ``python -m tests.generators.conformance.support``."""
    assert (ROOT / support.PAGE).read_text(encoding="utf-8") == support.page()
