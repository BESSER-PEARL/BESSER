"""Line-level attribution and the Agent Trace record (issue #620)."""

import json
import os
import re
import shutil
import threading
import time
import tracemalloc

import pytest

from besser.spec_driven_agent.state import agent_trace as at
from besser.utilities.secret_redaction import (
    scrub_secret_files,
)


def _write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _ranges(record, path):
    """``[(start, end, contributor type, model_id), ...]`` for one file, by start line."""
    entry = next(f for f in record["files"] if f["path"] == path)
    out = []
    for conversation in entry["conversations"]:
        contributor = conversation["contributor"]
        for r in conversation["ranges"]:
            out.append((r["start_line"], r["end_line"], contributor["type"], contributor.get("model_id")))
    return sorted(out)


def _record(root, run_id="run1", model_id="openai/gpt-4o"):
    state = at.reconcile_workspace(root, at.ai_contributor(model_id, run_id))
    return state, at.build_trace_record(
        root, state, run_id=run_id, besser_version="9.9.9", base_generator="django", model_id=model_id,
    )


def test_untouched_scaffold_lines_stay_with_the_generator_and_edits_go_to_the_ai(tmp_path):
    root = str(tmp_path)
    _write(root, "app/models.py", "a\nb\nc\nd\n")
    at.record_generated_files(root, ["app/models.py"], "django", "9.9.9")
    # The LLM edits one line, inserts two, and writes a new file.
    _write(root, "app/models.py", "a\nB\nc\nx\ny\nd\n")
    _write(root, "app/extra.py", "1\n2\n")

    state, record = _record(root)

    assert _ranges(record, "app/models.py") == [
        (1, 1, "unknown", None),
        (2, 2, "ai", "openai/gpt-4o"),
        (3, 3, "unknown", None),
        (4, 5, "ai", "openai/gpt-4o"),
        (6, 6, "unknown", None),
    ]
    assert _ranges(record, "app/extra.py") == [(1, 2, "ai", "openai/gpt-4o")]
    meta = record["metadata"][at.METADATA_KEY]
    assert meta["lines"] == {"generator": 3, "ai": 5, "human": 0, "unknown": 0, "package_manager": 0,
                             "ai_external": 0}
    assert meta["run_id"] == "run1" and meta["base_generator"] == "django"
    # Generator ranges name the generator; AI ranges name the run.
    models = next(f for f in record["files"] if f["path"] == "app/models.py")
    related = {c["contributor"]["type"]: c["related"] for c in models["conversations"]}
    assert related["unknown"] == [{"type": "generator", "url": "urn:besser:generator:django@9.9.9"}]
    assert related["ai"] == [{"type": "session", "url": "urn:besser:run:run1"}]

    share = at.ai_share(state, "run1")
    assert share["aiLines"] == 5 and share["aiLinesThisRun"] == 5 and share["totalLines"] == 8
    assert share["files"] == [
        {"path": "app/models.py", "aiLines": 3, "totalLines": 6, "aiPct": 50.0},
        {"path": "app/extra.py", "aiLines": 2, "totalLines": 2, "aiPct": 100.0},
    ]


def test_record_has_the_required_agent_trace_fields(tmp_path):
    root = str(tmp_path)
    _write(root, "main.py", "print('hi')\n")
    _, record = _record(root)
    # The schema's own pattern (agent-trace.dev, schemas/v1/trace-record.json).
    assert re.fullmatch(r"[0-9]+\.[0-9]+", record["version"])
    assert record["id"] and record["timestamp"]
    assert record["tool"] == {"name": at.TOOL_NAME, "version": "9.9.9"}
    (rng,) = record["files"][0]["conversations"][0]["ranges"]
    assert rng["start_line"] == 1 and rng["end_line"] == 1
    assert rng["content_hash"].startswith("sha256:")
    path = at.write_trace_record(root, record, "run1")
    assert path == os.path.join(root, ".agent-trace", "run1.json")
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle) == record


def test_a_regenerated_file_goes_back_to_the_generator(tmp_path):
    root = str(tmp_path)
    _write(root, "a.py", "x\n")
    at.reconcile_workspace(root, at.ai_contributor("m", "r"))
    at.record_generated_files(root, ["a.py"], "backend")
    _, record = _record(root)
    assert _ranges(record, "a.py") == [(1, 1, "unknown", None)]


def test_human_edits_between_runs_are_attributed_to_a_human(tmp_path):
    root = str(tmp_path)
    _write(root, "main.py", "g1\ng2\n")
    at.record_generated_files(root, ["main.py"], "backend")
    _write(root, "main.py", "g1\nai\ng2\n")
    at.reconcile_workspace(root, at.ai_contributor("openai/gpt-4o", "run1"))

    # Pushed, edited on GitHub, imported back as the seed of a new run.
    _write(root, "main.py", "g1\nai\nhuman\ng2\n")
    _write(root, "notes.md", "added by hand\n")
    at.seed_attribution(root)
    # The new run's LLM appends a line with another model.
    _write(root, "main.py", "g1\nai\nhuman\ng2\nai2\n")
    _, record = _record(root, run_id="run2", model_id="anthropic/claude")

    assert _ranges(record, "main.py") == [
        (1, 1, "unknown", None),
        (2, 2, "ai", "openai/gpt-4o"),
        (3, 3, "human", None),
        (4, 4, "unknown", None),
        (5, 5, "ai", "anthropic/claude"),
    ]
    assert _ranges(record, "notes.md") == [(1, 1, "human", None)]


def test_files_a_github_push_adds_are_not_credited_to_a_human(tmp_path):
    # The push copies the run's state, then writes buml/ and scrubs secrets;
    # continuing from that repo must not credit any of it to a person.
    run, repo = str(tmp_path / "run"), str(tmp_path / "repo")
    _write(run, "main.py", "g1\n")
    _write(run, "app/buml/kept.py", "x\n")
    _write(run, ".env.example", "OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz\n")
    at.record_generated_files(run, ["main.py"], "backend")
    at.reconcile_workspace(run, at.ai_contributor("m", "r"))
    scrub_secret_files(run)                          # the run's own packaging scrub
    at.reconcile_workspace(run, at.generator_contributor("secret_redaction"))

    shutil.copytree(run, repo)
    _write(repo, "buml/domain_model.py", "domain = DomainModel('Library')\n")
    _write(repo, "buml/diagrams.json", '{"project": {}}\n')
    scrub_secret_files(repo)                         # the push's scrub
    at.seed_attribution(repo)

    state = at.AttributionState.load(repo)
    assert not any(p.startswith("buml/") for p in state.files)
    assert "app/buml/kept.py" in state.files         # only the top-level model dir
    kinds = {state.contributors[i]["kind"] for _, owners in state.files.values() for i in owners}
    assert at.KIND_HUMAN not in kinds


def test_a_seed_without_attribution_is_unknown(tmp_path):
    root = str(tmp_path)
    _write(root, "main.py", "old\n")
    at.seed_attribution(root)
    _write(root, "main.py", "old\nnew\n")
    _, record = _record(root)
    assert _ranges(record, "main.py") == [(1, 1, "unknown", None), (2, 2, "ai", "openai/gpt-4o")]


def test_internals_binaries_and_excluded_dirs_are_not_attributed(tmp_path):
    root = str(tmp_path)
    _write(root, "main.py", "x\n")
    _write(root, ".besser_recipe.json", "{}\n")
    _write(root, ".agent-trace/old.json", "{}\n")
    _write(root, "BESSER_GENERATION.md", "provenance\n")
    _write(root, "node_modules/pkg/index.js", "x\n")
    _write(root, "app.log", "x\n")
    with open(os.path.join(root, "logo.png"), "wb") as handle:
        handle.write(b"\x89PNG\x00\x01")
    state = at.reconcile_workspace(root, at.ai_contributor("m", "r"), {"node_modules", "*.log"})
    assert set(state.files) == {"main.py"}


def test_deleted_files_drop_out_and_state_round_trips(tmp_path):
    root = str(tmp_path)
    _write(root, "a.py", "1\n2\n")
    _write(root, "b.py", "3\n")
    at.record_generated_files(root, ["a.py", "b.py"], "backend")
    os.remove(os.path.join(root, "b.py"))
    _write(root, "a.py", "1\n2\n3\n")
    state = at.reconcile_workspace(root, at.ai_contributor("m", "r"))
    loaded = at.AttributionState.load(root)
    assert set(loaded.files) == {"a.py"}
    kinds = [loaded.contributors[i]["kind"] for i in loaded.files["a.py"][1]]
    assert kinds == ["generator", "generator", "ai"]
    assert [state.contributors[i] for i in state.files["a.py"][1]] == [
        loaded.contributors[i] for i in loaded.files["a.py"][1]
    ]


def test_a_corrupt_state_file_is_refused_not_silently_replaced(tmp_path):
    root = str(tmp_path)
    _write(root, "a.py", "1\n")
    _write(root, at.ATTRIBUTION_FILENAME, '{"contributors": [{"kind": "ai"}], "files": {"a": {"hashes": "x", "runs": [[5, 1]]}}}')
    with pytest.raises(at.AttributionStateError):
        at.AttributionState.load(root)
    # Packaging must drop the record rather than credit every line to the AI.
    with pytest.raises(at.AttributionStateError):
        at.reconcile_workspace(root, at.ai_contributor("m", "r"))


def test_a_hash_blob_that_is_not_whole_hashes_is_refused(tmp_path):
    root = str(tmp_path)
    state = {"contributors": [{"kind": "ai"}], "files": {"a": {"hashes": "x" * 13, "runs": [[0, 2]]}}}
    _write(root, at.ATTRIBUTION_FILENAME, json.dumps(state))
    with pytest.raises(at.AttributionStateError):
        at.AttributionState.load(root)
    state["files"]["a"]["hashes"] = ["x" * 12]
    _write(root, at.ATTRIBUTION_FILENAME, json.dumps(state))
    with pytest.raises(at.AttributionStateError):
        at.AttributionState.load(root)


def test_a_seed_with_an_untrusted_state_is_unknown(tmp_path):
    root = str(tmp_path)
    _write(root, "main.py", "old\n")
    _write(root, at.ATTRIBUTION_FILENAME, "not json")
    assert at.seed_attribution(root) is True
    _write(root, "main.py", "old\nnew\n")
    _, record = _record(root)
    assert _ranges(record, "main.py") == [(1, 1, "unknown", None), (2, 2, "ai", "openai/gpt-4o")]


def test_a_failed_generator_update_makes_the_run_drop_its_record(tmp_path, monkeypatch):
    root = str(tmp_path)
    _write(root, "main.py", "g\n")

    def boom(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(at.AttributionState, "set_file", boom)
    at.record_generated_files(root, ["main.py"], "backend")   # never raises
    monkeypatch.undo()
    # The generator's lines are missing from the state: reconciling now
    # would credit them to the AI, so the state refuses to load.
    with pytest.raises(at.AttributionStateError):
        at.reconcile_workspace(root, at.ai_contributor("m", "r"))
    at.discard_attribution(root)
    assert not os.path.exists(os.path.join(root, at.ATTRIBUTION_FILENAME))


def test_parallel_generators_keep_every_file(tmp_path):
    # Generator tools run in parallel threads; each one used to load, update
    # and save the state unlocked, so the last save dropped the others' files.
    root = str(tmp_path)
    generators = [f"g{i}" for i in range(6)]
    for name in generators:
        for k in range(40):
            _write(root, f"{name}/f{k}.py", "x = 1\n" * 50)
    threads = [
        threading.Thread(
            target=at.record_generated_files,
            args=(root, [f"{name}/f{k}.py" for k in range(40)], name),
        )
        for name in generators
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    state = at.AttributionState.load(root)
    assert len(state.files) == 6 * 40
    for rel, (_hashes, owners) in state.files.items():
        assert {state.contributors[i]["generator"] for i in owners} == {rel.split("/")[0]}


def test_a_crafted_run_count_is_rejected_before_it_is_allocated(tmp_path):
    # An imported repo's state file is untrusted: a one-line file claiming
    # millions of lines used to allocate them before checking the hash count.
    root = str(tmp_path)
    state = {"contributors": [{"kind": "ai"}], "files": {"a": {"hashes": "x" * 12, "runs": [[0, 20_000_000]]}}}
    _write(root, at.ATTRIBUTION_FILENAME, json.dumps(state))
    tracemalloc.start()
    try:
        with pytest.raises(at.AttributionStateError):
            at.AttributionState.load(root)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10_000_000
    for runs in ([[0, 2], [0, -1]], [[0, 1.0]], [[0, "1"]], [[0, True]], [[0]]):
        state["files"]["a"]["runs"] = runs
        _write(root, at.ATTRIBUTION_FILENAME, json.dumps(state))
        with pytest.raises(at.AttributionStateError):
            at.AttributionState.load(root)
    state["files"]["a"]["runs"] = [[0, 1]]
    _write(root, at.ATTRIBUTION_FILENAME, json.dumps(state))
    assert at.AttributionState.load(root).files["a"] == (["x" * 12], [0])


def test_a_long_repetitive_file_reconciles_quickly(tmp_path):
    # The line diff is quadratic here: 60k lines took minutes in _package_result.
    root = str(tmp_path)
    lines = ["{", "  x", "}"] * 20_000
    _write(root, "big.json", "\n".join(lines) + "\n")
    at.record_generated_files(root, ["big.json"], "backend")
    lines[30_000] = "  changed"
    _write(root, "big.json", "\n".join(lines) + "\n")
    started = time.monotonic()
    state = at.reconcile_workspace(root, at.ai_contributor("m", "r"))
    assert time.monotonic() - started < 3
    kinds = [state.contributors[i]["kind"] for i in state.files["big.json"][1]]
    assert kinds.count("ai") == 1 and kinds[30_000] == "ai"


def test_model_ids_use_the_provider_prefix():
    assert at.normalize_model_id("openai", "gpt-4o") == "openai/gpt-4o"
    assert at.normalize_model_id("anthropic", "anthropic/claude") == "anthropic/claude"
    assert at.normalize_model_id("openai", "") is None


@pytest.mark.parametrize("provider", ["free", "sponsored", "pia", "gateway", "local"])
def test_a_hosted_route_never_publishes_its_provider_side_model_id(provider):
    for model in ("vendor-x/secret-model:free", "secret-model-contributor", "plain"):
        assert at.normalize_model_id(provider, model) == provider


@pytest.mark.parametrize("model", ["gpt 4o", "m" * 101, "sk-" + "a1B2" * 12, "gpt-4o\nsecret"])
def test_a_public_provider_model_that_is_not_a_plain_id_is_not_published(model):
    assert at.normalize_model_id("openai", model) == "openai"


def test_the_run_recipe_publishes_only_the_public_model_label():
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import redact_recipe_models
    recipe = {"llm_model": "vendor-x/secret-model:free", "usage": {"model": "vendor-x/secret-model:free", "api_calls": 3}}
    redact_recipe_models(recipe, "gateway")
    assert recipe == {"llm_model": "gateway", "usage": {"model": "gateway", "api_calls": 3}}
    recipe = {"llm_model": "gpt-4o", "usage": {"model": "gpt-4o"}}
    redact_recipe_models(recipe, "openai")
    assert recipe["llm_model"] == recipe["usage"]["model"] == "openai/gpt-4o"


def test_a_generator_rerun_does_not_take_over_the_models_files(tmp_path):
    # Through ToolExecutor: a Phase 2 re-run writes into a folder that also
    # holds a file the model added; only the generator's own output is its.
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    root = str(tmp_path)
    executor = ToolExecutor(workspace=root)
    out = executor._gen_dir("python")
    _write(root, "python/classes.py", "class A:\n    pass\n")
    executor._track_generated_files(out)

    _write(root, "python/extra.py", "def helper():\n    return 1\n")   # the model's file
    out = executor._gen_dir("python")                                 # re-run
    _write(root, "python/classes.py", "class A:\n    x = 1\n")
    files = executor._track_generated_files(out)

    assert {f["path"] for f in files} == {"python/classes.py", "python/extra.py"}
    assert "python/extra.py" not in executor._generator_files
    assert "python/classes.py" in executor._generator_files
    _, record = _record(root)
    assert _ranges(record, "python/classes.py") == [(1, 2, "unknown", None)]
    assert _ranges(record, "python/extra.py") == [(1, 2, "ai", "openai/gpt-4o")]
    classes = next(f for f in record["files"] if f["path"] == "python/classes.py")
    (related,) = classes["conversations"][0]["related"]
    assert related["url"].startswith("urn:besser:generator:python")


def test_a_package_manager_lock_file_is_never_credited_to_the_ai(tmp_path):
    root = str(tmp_path)
    _write(root, "frontend/package-lock.json", '{\n  "lockfileVersion": 3\n}\n')
    _write(root, "frontend/src/App.jsx", "export default 1;\n")

    _state, record = _record(root)

    assert _ranges(record, "frontend/package-lock.json") == [(1, 3, "unknown", None)]
    assert _ranges(record, "frontend/src/App.jsx") == [(1, 1, "ai", "openai/gpt-4o")]
    assert record["metadata"][at.METADATA_KEY]["lines"]["ai"] == 1


def test_lines_a_harness_step_writes_are_not_credited_to_the_ai(tmp_path):
    root = str(tmp_path)
    _write(root, "app/main.py", "a\nb\n")
    at.record_generated_files(root, ["app/main.py"], "django", "9.9.9")
    # The model edits two files before the harness step runs.
    _write(root, "app/main.py", "a\nB\n")
    _write(root, "frontend/package.json", '{\n  "name": "x"\n}\n')

    with at.harness_writes(root, "scaffold_repair"):
        _write(root, "README.md", "# Run it\n")
        _write(root, "frontend/package.json", '{\n  "name": "x",\n  "scripts": {}\n}\n')

    _state, record = _record(root)

    assert _ranges(record, "README.md") == [(1, 1, "unknown", None)]
    # The model's lines stay the model's; the two lines the harness rewrote or added are the harness's.
    assert _ranges(record, "frontend/package.json") == [
        (1, 1, "ai", "openai/gpt-4o"), (2, 3, "unknown", None), (4, 4, "ai", "openai/gpt-4o")]
    assert _ranges(record, "app/main.py") == [(1, 1, "unknown", None), (2, 2, "ai", "openai/gpt-4o")]


def test_files_the_harness_writes_during_a_run_are_not_credited_to_the_ai(tmp_path):
    from tests.spec_driven_agent.test_phase3_toolchain import _build_orchestrator

    orch = _build_orchestrator(tmp_path)
    root = orch.output_dir
    _write(root, "web/package.json", json.dumps({
        "name": "orders", "scripts": {"dev": "vite"},
        "dependencies": {"react": "^18.2.0", "react-dom": "^18.2.0"},
        "devDependencies": {"vite": "^5.0.0", "@vitejs/plugin-react": "^4.0.0"}}, indent=2) + "\n")
    _write(root, "web/index.html", '<div id="root"></div><script type="module" src="/src/main.jsx"></script>\n')
    _write(root, "web/src/main.jsx", "export const order = 1;\n")

    orch._ensure_gitignore()
    orch._repair_build_configuration()

    _state, record = _record(root)
    by_type = {}
    for entry in record["files"]:
        for conversation in entry["conversations"]:
            by_type.setdefault(entry["path"], set()).add(conversation["contributor"]["type"])
    harness_written = {".gitignore", "web/vite.config.mjs"}
    assert harness_written <= set(by_type)
    assert all(by_type[path] == {"unknown"} for path in harness_written)
    assert by_type["web/src/main.jsx"] == {"ai"}
