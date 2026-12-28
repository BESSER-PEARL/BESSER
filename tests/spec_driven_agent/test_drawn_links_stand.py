"""The links of the class diagram stand unless the user's own words ask to change one.

Training run r2 (2026-12-25): "manage courses and their topics" on a drawn many-to-many link. The
extraction saw the request alone and wrote "Topics belong to the course they are listed under"; the
planner turned that into a one-to-many link, and nothing told the user.
"""
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType
from besser.spec_driven_agent.planning import gap_analyzer
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.validation.issues import DIAGRAM_LINK, _classify_issue, is_not_confirmed
from besser.spec_driven_agent.validation.model_conformance import links_drawn_otherwise
from besser.spec_driven_agent.validation.user_wording import user_sentence
from tests.spec_driven_agent.test_model_drift import (
    _deals,
    _generate,
    _mail,
    _orchestrator,
    _quiz,
    _recommendations,
    _registrations,
    _shop,
    _talks,
)

REQUEST = "Build an app to manage courses and their topics. A topic must belong to exactly one course."
LINE = "TopicsOfCourse: Topic.courses [0..*], Course.topics [0..*]"


def _training() -> DomainModel:
    course, topic = Class(name="Course"), Class(name="Topic")
    for cls in (course, topic):
        cls.attributes = {Property(name="title", type=StringType)}
    link = BinaryAssociation(name="TopicsOfCourse", ends={
        Property(name="courses", type=course, multiplicity=Multiplicity(0, "*")),
        Property(name="topics", type=topic, multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="Training", types={course, topic}, associations={link})


class _Client:
    model, _client = "mock-model", True

    def __init__(self, **answer):
        self.answer, self.prompts = answer, []

    def chat(self, *, system, messages, tools, **_):
        self.prompts.append(messages[0]["content"])
        return {"stop_reason": "tool_use",
                "content": [SimpleNamespace(type="tool_use", id="t", name=tools[0]["name"], input=self.answer)]}


def _item(**claim) -> dict:
    return {"text": "A topic belongs to exactly one course.", "subject": "app", "met_by": "declaration",
            **({"changes_link": claim} if claim else {})}


def _links_in(prompt: str) -> bool:
    return all(end in prompt for end in ("TopicsOfCourse:", "Topic.courses [0..*]", "Course.topics [0..*]"))


def test_the_extraction_and_the_planner_see_the_links():
    client = _Client(requirements=[_item()])
    ledger.extract_requirements(REQUEST, client, domain_model=_training())
    ledger.extract_requirements(REQUEST, client)
    assert _links_in(client.prompts[0]) and "links" not in client.prompts[1]

    follow = _Client(requirements=[_item()], replaces=[], continues=False)
    ledger.extract_follow_up([{"id": 1, "text": "Courses can be listed.", "kind": ""}], REQUEST, "Build a course app.",
                             follow, domain_model=_training())
    assert _links_in(follow.prompts[0])

    for generator in ("generate_fastapi_backend", None):
        planner = _Client(tasks=[])
        gap_analyzer.analyze_gaps_via_llm(REQUEST, generator, _training(), "backend/main_api.py", planner)
        assert _links_in(planner.prompts[0])


@pytest.mark.parametrize("claim,kept", [
    ({"association": "TopicsOfCourse", "words": "A topic must belong to  exactly one course"}, "TopicsOfCourse"),
    ({"association": "TopicsOfCourse", "words": "topics belong to the course they are listed under"}, None),
    ({"association": "TopicsOfCourse", "words": ""}, None),
    ({"association": "Enrolments", "words": "A topic must belong to exactly one course"}, None),
    ({}, None),
])
def test_a_link_is_changed_only_in_the_users_own_words(claim, kept):
    [item] = ledger.extract_requirements(REQUEST, _Client(requirements=[_item(**claim)]), domain_model=_training())
    assert item.get(ledger.CHANGES_LINK_FIELD) == kept


@pytest.mark.parametrize("model", [_recommendations, _shop, _deals, _quiz, _mail, _talks, _registrations, _training])
def test_the_generators_own_code_keeps_every_link(model, tmp_path):
    _generate(model(), tmp_path)
    assert links_drawn_otherwise(str(tmp_path), model()) == []


# As training run r2 delivered it: the end renamed to the singular, and with the drawn name kept.
_ONE = ('Topic.{0}: Mapped_["Course"] = relationship("Course", back_populates="topics", uselist=False, '
        'foreign_keys=[Topic.course_id])')


def _changed(tmp_path, name: str = "course"):
    orm = _generate(_training(), tmp_path)
    lines = [_ONE.format(name) if line.startswith("Topic.courses:") else line
             for line in orm.read_text(encoding="utf-8").splitlines()]
    assert _ONE.format(name) in lines
    orm.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("name", ["course", "courses"])
def test_a_link_the_code_narrowed_is_found(tmp_path, name):
    _changed(tmp_path, name)
    [(association, what)] = links_drawn_otherwise(str(tmp_path), _training())
    assert association == "TopicsOfCourse"
    assert "each Topic several Course (courses, 0..*)" in what and "only one" in what and "Course.topics" not in what


def test_a_link_the_code_widened_is_found(tmp_path):
    orm = _generate(_deals(), tmp_path)
    text = orm.read_text(encoding="utf-8")
    one = 'DealLine.lineDeal: Mapped_["Deal"] = relationship("Deal", back_populates="lines", uselist=False'
    assert one in text
    orm.write_text(text.replace(one, one.replace('["Deal"]', '[List_["Deal"]]').replace(", uselist=False", "")),
                   encoding="utf-8")
    assert [name for name, _ in links_drawn_otherwise(str(tmp_path), _deals())] == ["DealLine_Deal"]


def test_the_user_is_told_of_a_changed_link_nobody_asked_for(tmp_path):
    _changed(tmp_path)
    orch = _orchestrator(tmp_path, _training())
    orch._requirements, orch._requirements_source = [{"id": 1, "text": "Topics can be listed.", "kind": ""}], "extracted"

    [finding] = orch._diagram_link_issues()
    issue = _classify_issue(finding)
    assert finding.startswith(DIAGRAM_LINK) and issue.severity == "warning" and not is_not_confirmed(issue)
    said = user_sentence(finding)
    assert "TopicsOfCourse" in said and "No requirement read from the request asks for this." in said

    # The editor's requirements carry no such mark, so the warning does not say what was asked.
    orch._requirements_source = "editor"
    assert "asks for this" not in orch._diagram_link_issues()[0]


def test_a_change_the_user_asked_for_is_not_warned_about_also_on_the_next_edit(tmp_path):
    _changed(tmp_path)
    orch = _orchestrator(tmp_path, _training())
    asked = {"id": 1, "text": "A topic belongs to one course.", "kind": "", ledger.CHANGES_LINK_FIELD: "TopicsOfCourse"}
    orch._requirements = [asked]
    assert orch._diagram_link_issues() == []

    # The recipe keeps the mark with the verdict, and the next edit reads it from there.
    recorded = ledger._recorded_verdict({**ledger._verdict_identity(1, asked), "status": "implemented"})
    orch._requirements, orch._previous_verdicts = None, [recorded]
    assert orch._diagram_link_issues() == []
