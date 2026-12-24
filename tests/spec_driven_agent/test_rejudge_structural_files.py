"""The focused re-judge is shown the files a requirement is about by the app's structure.

Live evidence: a requirement that every endpoint has automated tests was judged again
with the routers shown and no test file, though the workspace had five test modules
whose 87 tests passed; a "no JavaScript framework" requirement of a server-rendered
app was judged again with its stylesheet and app module, never its templates. The
re-judge's digest held only the files the first verdict named.
"""
import pytest

from besser.BUML.metamodel.structural import DomainModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - judge_coverage is replaced
        raise AssertionError("no LLM call expected")


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _orchestrator(root, requirement):
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="Shop"),
                                   output_dir=str(root), enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = requirement["text"]
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(requirement)]
    return orchestrator


def _judge(monkeypatch, requirement, *answers):
    digests, script = [], list(answers)

    def judge(requirements, digest, client, **kwargs):
        digests.append(digest)
        return [dict(requirement, **script.pop(0))]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return digests


UNKNOWN = {"status": "unverified", "evidence": "", "note": "the tests were not shown",
           "inspection_paths": ["backend/routers/order.py"]}


@pytest.fixture
def api(tmp_path):
    _write(tmp_path, "backend/main_api.py",
           "from fastapi import FastAPI\nfrom routers import order\napp = FastAPI()\napp.include_router(order.router)\n")
    _write(tmp_path, "backend/routers/order.py",
           "from fastapi import APIRouter\nrouter = APIRouter()\n\n@router.get('/order/')\ndef orders():\n    return []\n")
    _write(tmp_path, "backend/tests/test_order_api.py",
           "def test_orders(client):\n    assert client.get('/order/').status_code == 200\n")
    return tmp_path


def test_a_rejudge_of_an_uncited_verdict_is_shown_the_tests_and_the_routing_file(api, monkeypatch):
    requirement = {"id": 1, "text": "Every endpoint has an automated test", "kind": ""}
    digests = _judge(monkeypatch, requirement, UNKNOWN, UNKNOWN)
    _orchestrator(api, requirement)._collect_requirement_issues()
    whole, focused = digests
    assert "### backend/tests/test_order_api.py" not in whole
    assert "### backend/tests/test_order_api.py" in focused
    assert "### backend/main_api.py" in focused
    assert len(focused) <= ledger._DIGEST_MAX_TOTAL_CHARS


def test_a_cited_verdict_that_names_no_test_is_not_shown_the_tests(api, monkeypatch):
    requirement = {"id": 1, "text": "Orders are listed", "kind": ""}
    cited = {"status": "unverified", "note": "the quote was not located",
             "evidence": [{"path": "backend/routers/order.py", "line": "return orders_list"}]}
    digests = _judge(monkeypatch, requirement, cited, cited)
    _orchestrator(api, requirement)._collect_requirement_issues()
    assert len(digests) == 2
    assert "### backend/tests/test_order_api.py" not in digests[1]
    assert "### backend/main_api.py" in digests[1]


def test_a_server_rendered_app_is_judged_again_with_its_templates_and_static_files(tmp_path, monkeypatch):
    _write(tmp_path, "app.py", "from flask import Flask, render_template\napp = Flask(__name__)\n\n"
                               "@app.route('/')\ndef index():\n    return render_template('list.html')\n")
    _write(tmp_path, "templates/list.html", "<ul>{% for order in orders %}<li>{{ order.name }}</li>{% endfor %}</ul>\n")
    _write(tmp_path, "static/style.css", "ul { margin: 0; }\n")
    requirement = {"id": 1, "text": "The order list is a plain server-rendered page", "kind": ""}
    unknown = {"status": "unverified", "evidence": [{"path": "app.py", "line": "app = Flask(__name__)"}],
               "note": "the templates were not shown", "inspection_paths": ["templates/list.html"]}
    digests = _judge(monkeypatch, requirement, unknown, unknown)
    _orchestrator(tmp_path, requirement)._collect_requirement_issues()
    assert "### templates/list.html" not in digests[0]
    assert "### templates/list.html" in digests[1]
    assert "### static/style.css" in digests[1]


def test_the_structural_files_of_an_app(api):
    structure = ledger.structural_files(str(api))
    assert structure == {"tests": ["backend/tests/test_order_api.py"], "pages": [],
                         "routing": ["backend/main_api.py"]}
    # Neither the tests nor templates join the judged sources the citation check reads.
    assert "backend/tests/test_order_api.py" not in ledger._source_files(str(api))
