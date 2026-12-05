"""The run records a shell command could rewrite are sealed by the harness.

The line attribution, its start state and the stored generator output sit at the
workspace root, where the run's shell writes; only the checkpoint and the recipe are
put back after a command (``tool_executor._COMMAND_GUARDED_RECORDS``). A command that
rewrote ``.besser_attribution.json`` was taken for the harness's own state: the next
generator write saved on top of it and packaging built the Agent Trace record from it.
A store that came with an app from GitHub was merged against without a check when it
carried no model to check it with.
"""

import json
import os

import pytest

from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.pipeline.regeneration import regenerate
from besser.spec_driven_agent.state import agent_trace as at
from besser.spec_driven_agent.state import record_seal
from besser.spec_driven_agent.state.generator_output import (
    GeneratorOutputError,
    attach_model,
    discard_generator_output,
    load_generator_output,
    store_generator_output,
)
from besser.utilities.provenance import GENERATOR_OUTPUT_FILENAME
from besser.utilities.workspace_fs import copytree_plain
from tests.spec_driven_agent.shelf_app import GENERATOR, generate_backend, shelf_model

RECORDS = (at.ATTRIBUTION_FILENAME, at.START_STATE_FILENAME, GENERATOR_OUTPUT_FILENAME)


def _write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _forge_state(root):
    """What a steered command does: every line of the state becomes a person's."""
    path = os.path.join(root, at.ATTRIBUTION_FILENAME)
    with open(path, encoding="utf-8") as handle:
        state = json.load(handle)
    state["contributors"] = [{"kind": "human"} for _ in state["contributors"]]
    _write(root, at.ATTRIBUTION_FILENAME, json.dumps(state))


@pytest.fixture
def run(tmp_path):
    """A run workspace whose seal has started, as the runner starts it before the agent runs."""
    workspace = tmp_path / "run"
    workspace.mkdir()
    record_seal.start_seal(str(workspace), RECORDS)
    return str(workspace)


# -- the attribution state ---------------------------------------------------------


def test_a_command_that_rewrites_the_attribution_state_is_detected(run):
    _write(run, "app/models.py", "a\nb\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _forge_state(run)

    with pytest.raises(at.AttributionStateError) as raised:
        at.AttributionState.load(run)
    assert raised.value.reason == record_seal.CHANGED_OUTSIDE
    assert record_seal.changed_records(run) == [at.ATTRIBUTION_FILENAME]
    with pytest.raises(at.AttributionStateError):
        at.reconcile_workspace(run, at.ai_contributor("openai/gpt-4o", "run1"))


def test_the_next_generator_write_does_not_take_a_forged_state_over(run):
    _write(run, "app/models.py", "a\nb\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _forge_state(run)
    forged = open(os.path.join(run, at.ATTRIBUTION_FILENAME), "rb").read()

    _write(run, "app/views.py", "c\n")
    at.record_generated_files(run, ["app/views.py"], "django")

    assert open(os.path.join(run, at.ATTRIBUTION_FILENAME), "rb").read() == forged
    assert record_seal.changed_records(run) == [at.ATTRIBUTION_FILENAME]


def test_a_state_planted_before_the_harness_writes_one_is_detected(run):
    _write(run, "app/models.py", "a\n")
    _write(run, at.ATTRIBUTION_FILENAME, json.dumps({
        "version": 1, "contributors": [{"kind": "human"}],
        "files": {"app/models.py": {"hashes": at.line_hashes(["a"])[0], "runs": [[0, 1]]}}}))

    with pytest.raises(at.AttributionStateError):
        at.AttributionState.load(run)


def test_a_deleted_state_is_detected(run):
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    os.remove(os.path.join(run, at.ATTRIBUTION_FILENAME))

    with pytest.raises(at.AttributionStateError):
        at.AttributionState.load(run)
    assert record_seal.changed_records(run) == [at.ATTRIBUTION_FILENAME]


def test_a_changed_start_state_is_detected(run):
    _write(run, "app/models.py", "a\n")
    at.seed_attribution(run)
    _write(run, at.START_STATE_FILENAME, '{"version": 1, "contributors": [], "files": {}}')

    assert record_seal.changed_records(run) == [at.START_STATE_FILENAME]


def test_every_harness_write_keeps_the_seal(run):
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _write(run, "app/models.py", "a\nb\n")
    at.reconcile_workspace(run, at.ai_contributor("openai/gpt-4o", "run1"))
    with at.harness_writes(run, "dependency_pin"):
        _write(run, "requirements.txt", "fastapi==0.1\n")
    at.anchor_attribution(run, "run1")
    assert record_seal.changed_records(run) == []

    at.discard_attribution(run)
    assert at.AttributionState.load(run) is None
    assert record_seal.changed_records(run) == []


def test_a_resumed_run_keeps_its_seal(run):
    # Starting the seal again (a resume) must not seal a state a command forged before the restart.
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _forge_state(run)

    record_seal.start_seal(run, RECORDS)

    assert record_seal.changed_records(run) == [at.ATTRIBUTION_FILENAME]


def test_a_workspace_without_a_seal_is_not_checked(tmp_path):
    root = str(tmp_path)
    _write(root, "app/models.py", "a\n")
    at.record_generated_files(root, ["app/models.py"], "django")
    _forge_state(root)

    assert at.AttributionState.load(root).contributors == [{"kind": "human"}]


def test_a_rollback_restores_the_seal_of_the_records_it_restores(run):
    from tests.spec_driven_agent.test_rollback_safety import _MockClient, _model
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    orch = LLMOrchestrator(llm_client=_MockClient(), domain_model=_model(), output_dir=run)
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    orch._create_snapshot()
    _write(run, "app/models.py", "a\nb\n")
    at.record_generated_files(run, ["app/models.py"], "django")

    assert orch._restore_snapshot() is True
    assert record_seal.changed_records(run) == []

    # A state forged in the snapshot itself stays detected once restored.
    orch._create_snapshot()
    _forge_state(os.path.join(run, ".besser_snapshot"))
    assert orch._restore_snapshot() is True
    assert record_seal.changed_records(run) == [at.ATTRIBUTION_FILENAME]


def _orchestrator(run):
    from tests.spec_driven_agent.test_rollback_safety import _MockClient, _model
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    return LLMOrchestrator(llm_client=_MockClient(), domain_model=_model(), output_dir=run)


def test_a_rollback_after_a_resume_restores_the_seal_of_the_records_it_restores(run):
    # The snapshot was taken by the process before the restart; the resumed one took none.
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _orchestrator(run)._create_snapshot()
    _write(run, "app/models.py", "a\nb\n")
    at.record_generated_files(run, ["app/models.py"], "django")

    assert _orchestrator(run)._restore_snapshot() is True
    assert record_seal.changed_records(run) == []
    assert at.AttributionState.load(run) is not None


def test_a_forged_snapshot_stays_detected_after_a_resume(run):
    # A command can rewrite the snapshot, and plant a seal for it there; neither is taken.
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _orchestrator(run)._create_snapshot()
    snapshot = os.path.join(run, ".besser_snapshot")
    _forge_state(snapshot)
    forged = open(os.path.join(snapshot, at.ATTRIBUTION_FILENAME), "rb").read()
    planted = {name: {"sha256": record_seal._digest(forged), "trusted": True} for name in [at.ATTRIBUTION_FILENAME]}
    _write(snapshot, "records.json", json.dumps(planted))
    _write(snapshot, ".besser_snapshot.seal/records.json", json.dumps(planted))

    assert _orchestrator(run)._restore_snapshot() is True
    assert record_seal.changed_records(run) == [at.ATTRIBUTION_FILENAME]


def test_an_unreadable_snapshot_seal_takes_every_restored_record_as_changed(run):
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _orchestrator(run)._create_snapshot()
    kept = os.path.join(record_seal.seal_dir(run), record_seal._SNAPSHOT_SEAL_FILENAME)
    assert os.path.isfile(kept)
    _write(record_seal.seal_dir(run), record_seal._SNAPSHOT_SEAL_FILENAME, "{not json")

    assert _orchestrator(run)._restore_snapshot() is True
    assert record_seal.changed_records(run) != []


def test_after_an_unreadable_snapshot_seal_every_record_stays_sealed(run):
    # An empty seal plus one later harness write is a seal of that record alone: the other
    # records would no longer be checked, so a forged store would be read and shipped.
    store_generator_output(run, "backend", {"backend/main.py": b"x\n"}, "9.9.9")
    _write(run, "app/models.py", "a\n")
    at.record_generated_files(run, ["app/models.py"], "django")
    _orchestrator(run)._create_snapshot()
    _write(record_seal.seal_dir(run), record_seal._SNAPSHOT_SEAL_FILENAME, "{not json")
    assert _orchestrator(run)._restore_snapshot() is True

    state = open(os.path.join(run, at.ATTRIBUTION_FILENAME), "rb").read()
    record_seal.write_sealed(run, at.ATTRIBUTION_FILENAME, state)  # the harness writes one record again
    _write(run, GENERATOR_OUTPUT_FILENAME, open(os.path.join(run, GENERATOR_OUTPUT_FILENAME)).read() + " ")

    assert GENERATOR_OUTPUT_FILENAME in record_seal.changed_records(run)
    with pytest.raises(GeneratorOutputError):
        load_generator_output(run, "backend")


def _two_harness_writes(run, name):
    """Two versions of record ``name`` as the harness writes them."""
    versions = []
    for text in ("a\n", "a\nb\n"):
        _write(run, "app/models.py", text)
        at.record_generated_files(run, ["app/models.py"], "django")
        store_generator_output(run, "backend", {"backend/main.py": text.encode()}, "9.9.9")
        versions.append(open(os.path.join(run, name), "rb").read())
    return versions


@pytest.mark.parametrize("name, read", [
    (at.ATTRIBUTION_FILENAME, lambda run: at.AttributionState.load(run)),
    (GENERATOR_OUTPUT_FILENAME, lambda run: load_generator_output(run, "backend")),
])
def test_a_read_racing_a_harness_write_does_not_read_as_changed_outside(run, name, read):
    # A judge or regenerate read in one thread, a generator call's write in another: the record
    # read before the write and the seal read after it must not read as a command's change.
    import threading
    import time

    versions = _two_harness_writes(run, name)
    stop = threading.Event()

    def harness_writes():
        count = 0
        while not stop.is_set():
            count += 1
            record_seal.write_sealed(run, name, versions[count % 2])
            time.sleep(0)  # let the reader in: a writer that keeps the lock would only starve it

    writer = threading.Thread(target=harness_writes)
    writer.start()
    deadline = time.monotonic() + 1
    try:
        for _ in range(200):
            read(run)
            if time.monotonic() > deadline:
                break
    finally:
        stop.set()
        writer.join()


# -- the generator store -----------------------------------------------------------------


def test_a_command_that_rewrites_the_generator_store_is_detected(run):
    _write(run, "backend/main.py", "app = 1\n")
    store_generator_output(run, "backend", {"backend/main.py": b"app = 1\n"}, "9.9.9")
    assert load_generator_output(run, "backend").trusted

    path = os.path.join(run, GENERATOR_OUTPUT_FILENAME)
    store = json.loads(open(path, encoding="utf-8").read())
    store["files"]["backend/main.py"] = "app = 1\nrate_limit = None\n"
    _write(run, GENERATOR_OUTPUT_FILENAME, json.dumps(store))

    with pytest.raises(GeneratorOutputError, match=record_seal.CHANGED_OUTSIDE):
        load_generator_output(run, "backend")
    assert record_seal.changed_records(run) == [GENERATOR_OUTPUT_FILENAME]
    discard_generator_output(run)
    assert record_seal.changed_records(run) == []


def _seeded(tmp_path, base, name="seeded"):
    """A modify run's workspace: ``base`` copied in, then the seal started."""
    workspace = tmp_path / name
    copytree_plain(str(base), str(workspace))
    record_seal.start_seal(str(workspace), RECORDS, base=str(base))
    return str(workspace)


def test_a_seeded_store_is_trusted_only_when_its_base_sealed_the_same_bytes(tmp_path, run):
    _write(run, "backend/main.py", "app = 1\n")
    store_generator_output(run, "backend", {"backend/main.py": b"app = 1\n"}, "9.9.9")

    assert load_generator_output(_seeded(tmp_path, run), "backend").trusted

    # An app imported from GitHub: no seal came with it.
    imported = tmp_path / "imported"
    copytree_plain(run, str(imported))
    assert not load_generator_output(_seeded(tmp_path, imported, "from_github"), "backend").trusted

    # A base whose store a command changed after the harness wrote it.
    store = json.loads(open(os.path.join(run, GENERATOR_OUTPUT_FILENAME), encoding="utf-8").read())
    store["besser_version"] = "9.9.8"
    _write(run, GENERATOR_OUTPUT_FILENAME, json.dumps(store))
    assert not load_generator_output(_seeded(tmp_path, run, "from_changed"), "backend").trusted


def test_attaching_the_model_keeps_an_unchecked_store_untrusted(tmp_path):
    workspace = tmp_path / "app"
    workspace.mkdir()
    _write(str(workspace), "backend/main.py", "app = 1\n")
    store_generator_output(str(workspace), "backend", {"backend/main.py": b"app = 1\n"}, "9.9.9")
    store = json.loads((workspace / GENERATOR_OUTPUT_FILENAME).read_text(encoding="utf-8"))
    store.pop("model", None)
    (workspace / GENERATOR_OUTPUT_FILENAME).write_text(json.dumps(store), encoding="utf-8")
    record_seal.start_seal(str(workspace), RECORDS)

    attach_model(str(workspace), {"name": "Shelf"})

    stored = load_generator_output(str(workspace), "backend")
    assert stored.model == {"name": "Shelf"} and not stored.trusted


def _imported_app(tmp_path, besser_version=None):
    """An app as a GitHub import brings it: generated, a security fix added by hand, and the
    store edited so that the fix reads as the generator's (the attack of ``test_a_store_edited_by_hand_is_not_used``).
    ``besser_version`` is the version the store claims, when not this BESSER's."""
    workspace = tmp_path / "app"
    workspace.mkdir()
    generate_backend(workspace, shelf_model())
    main = workspace / "backend" / "main_api.py"
    main.write_bytes(main.read_bytes() + b"# USER SECURITY FIX: keep the rate limiter\n")
    store = json.loads((workspace / GENERATOR_OUTPUT_FILENAME).read_text(encoding="utf-8"))
    store["files"]["backend/main_api.py"] = main.read_bytes().decode("utf-8")
    if besser_version:
        store["besser_version"] = besser_version
    (workspace / GENERATOR_OUTPUT_FILENAME).write_text(json.dumps(store), encoding="utf-8")
    record_seal.start_seal(str(workspace), RECORDS)
    return workspace, main


def test_an_imported_store_without_a_model_to_check_it_is_not_merged_against(tmp_path):
    workspace, main = _imported_app(tmp_path)

    regeneration, reason = regenerate(str(workspace), GENERATOR, shelf_model(isbn=True, author=True), set())

    assert regeneration is not None, reason
    assert "# USER SECURITY FIX" in main.read_text(encoding="utf-8")
    assert regeneration.method == "attribution"
    assert "could not be checked" in regeneration.merge_warning
    # The new output the generator wrote is this run's, so it is the next merge's base.
    assert load_generator_output(str(workspace), "backend").trusted


def test_an_imported_store_claiming_another_besser_version_is_not_merged_against(tmp_path):
    # After an upgrade the base check cannot run, and a rebuilt base is no check: the merge
    # takes a file the store holds byte for byte as untouched and replaces it with the new output.
    workspace, main = _imported_app(tmp_path, besser_version="0.0.1")

    regeneration, reason = regenerate(str(workspace), GENERATOR, shelf_model(isbn=True, author=True), set(),
                                      previous_domain_model=shelf_model())

    assert regeneration is not None, reason
    assert "# USER SECURITY FIX" in main.read_text(encoding="utf-8")
    assert regeneration.method == "attribution"
    assert "could not be checked" in regeneration.merge_warning


def test_an_imported_store_its_model_generates_is_merged_against(tmp_path):
    workspace = tmp_path / "app"
    workspace.mkdir()
    generate_backend(workspace, shelf_model())
    record_seal.start_seal(str(workspace), RECORDS)
    assert not load_generator_output(str(workspace), "backend").trusted

    regeneration, reason = regenerate(str(workspace), GENERATOR, shelf_model(isbn=True), set(),
                                      previous_domain_model=shelf_model())

    assert regeneration is not None, reason
    assert regeneration.method != "attribution" and not regeneration.merge_warning


def test_the_judge_digest_does_not_read_an_imported_store_as_generator_output(tmp_path):
    workspace, _main = _imported_app(tmp_path)
    files = ledger._source_files(str(workspace))

    assert ledger._written_shares(str(workspace), files) == {}

    store_generator_output(str(workspace), "backend", {"backend/main_api.py": b"x = 1\n"}, "9.9.9")
    assert "backend/main_api.py" in ledger._written_shares(str(workspace), files)
