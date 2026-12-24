"""Each run's own record survives in the repository: the trace folder's index, a resumed run's
seeded spend and the run that wrote a recipe's top-level fields.

Four apps built with the agent could not say what each iteration cost: the recipe holds the
latest run only (quizapplication@8a840f4 folds runs d227c631, a9fcc47f and 553d63f2 but has one
cost), and the 12 records in quizapplication@53f029a had no index.
"""
import json
import os

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state import agent_trace as at


def _record(root, run_id, timestamp):
    state = at.reconcile_workspace(str(root), at.ai_contributor("openai/gpt-4o", run_id))
    record = at.build_trace_record(str(root), state, run_id=run_id, timestamp=timestamp)
    return at.write_trace_record(str(root), record, run_id)


def _index(root):
    return json.loads((root / at.TRACE_DIRNAME / at.TRACE_INDEX_FILENAME).read_text(encoding="utf-8"))


def test_the_trace_folder_indexes_every_run_oldest_first(tmp_path):
    """quizapplication@53f029a holds 12 records and nothing that lists them."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _record(tmp_path, "b" * 32, "2026-11-20T12:37:18+00:00")
    _record(tmp_path, "a" * 32, "2026-11-20T14:32:31+00:00")

    assert _index(tmp_path) == [
        {"run_id": "b" * 32, "timestamp": "2026-11-20T12:37:18+00:00", "file": f".agent-trace/{'b' * 32}.json"},
        {"run_id": "a" * 32, "timestamp": "2026-11-20T14:32:31+00:00", "file": f".agent-trace/{'a' * 32}.json"},
    ]


def test_the_index_keeps_records_written_before_it_and_drops_entries_without_a_file(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _record(tmp_path, "c" * 32, "2026-11-19T09:00:00+00:00")
    # A repository's own index: an entry for a file that is not there, and one that is not an entry.
    (tmp_path / at.TRACE_DIRNAME / at.TRACE_INDEX_FILENAME).write_text(json.dumps(
        [{"run_id": "d" * 32, "timestamp": "2026-11-18T00:00:00+00:00", "file": f".agent-trace/{'d' * 32}.json"},
         "not an entry"]), encoding="utf-8")
    _record(tmp_path, "e" * 32, "2026-11-21T09:00:00+00:00")

    assert [entry["run_id"] for entry in _index(tmp_path)] == ["c" * 32, "e" * 32]


def test_a_resumed_run_records_the_spend_it_was_seeded_with():
    """A resume seeds the earlier attempt's cost while its token counters start at zero,
    so the recipe's cost and tokens disagreed and nothing said by how much."""
    tracker = UsageTracker("claude-sonnet-4-5", billed=True)
    tracker.seed_cost(0.25)
    tracker.seed_cost(0.5)

    summary = tracker.summary()
    assert summary["seeded_cost_usd"] == 0.75
    assert summary["estimated_cost_usd"] == 0.75 and summary["total_tokens"] == 0
    assert "seeded_cost_usd" not in UsageTracker("claude-sonnet-4-5").summary()  # a fresh run's usage is as before


class _Client:
    model = "claude-sonnet-4-5"

    def __init__(self):
        self.usage = UsageTracker(self.model)


def test_the_recipe_names_the_run_that_wrote_it(tmp_path):
    """A run that fails before writing its recipe ships the base's: its top-level fields are the
    base's while its run section is its own, and nothing in the file said so."""
    domain = DomainModel("Shop", types={Class("Item")})
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=domain, output_dir=str(tmp_path),
                                   enable_tracing=False, enable_checkpointing=False,
                                   enable_toolchain_validation=False)
    orchestrator.run_id = "f" * 32
    orchestrator._save_recipe("build a shop", elapsed=1.0)

    recipe = json.loads(open(os.path.join(tmp_path, ".besser_recipe.json"), encoding="utf-8").read())
    assert recipe["record_run_id"] == "f" * 32
