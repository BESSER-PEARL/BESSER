"""What the attribution records say about who wrote a run's output: lock files, push-written files,
moves, agent output that came back by hand, named authors, bytes and files, churn and status."""

import hashlib
import json
import os

from besser.spec_driven_agent.state import agent_trace as at


def _write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _kinds(state, rel):
    return [state.contributors[i]["kind"] for i in state.files[rel][1]]


def _record(root, run_id="run1", **kwargs):
    state = at.reconcile_workspace(root, at.ai_contributor("openai/gpt-4o", run_id))
    return state, at.build_trace_record(root, state, run_id=run_id, besser_version="9.9.9", **kwargs)


def _meta(record):
    return record["metadata"][at.METADATA_KEY]


def _conversations(record, path):
    return next(f for f in record["files"] if f["path"] == path)["conversations"]


# -- G18 lock files ----------------------------------------------------------


def test_lock_file_changed_by_a_person_is_not_human(tmp_path):
    """rectracker@4f22b98: package-lock.json was 3168 of 3592 ai lines; on development a
    person's npm install between runs still made the lock file human at the next seed."""
    root = str(tmp_path)
    _write(root, "web/package-lock.json", '{\n  "a": 1\n}\n')
    _record(root)
    _write(root, "web/package-lock.json", '{\n  "a": 2,\n  "b": 3\n}\n')   # npm install by hand
    at.seed_attribution(root)
    state = at.AttributionState.load(root)
    assert set(_kinds(state, "web/package-lock.json")) == {at.KIND_GENERATOR}
    assert {state.contributors[i].get("generator") for i in state.files["web/package-lock.json"][1]} == {
        "package_manager"}


def test_lock_file_lines_are_their_own_count_not_the_generators(tmp_path):
    """quiz@53f029a: web_app/frontend/package-lock.json (3,168 lines) sat inside one author's share;
    on development it counts as generator lines."""
    root = str(tmp_path)
    _write(root, "app/models.py", "a\nb\n")
    at.record_generated_files(root, ["app/models.py"], "django")
    _write(root, "web/package-lock.json", '{\n  "lockfileVersion": 3\n}\n')
    _, record = _record(root)
    lines = _meta(record)["lines"]
    assert lines["package_manager"] == 3
    assert lines["generator"] == 2 and lines["ai"] == 0


# -- G19 files the push writes -------------------------------------------------


def test_the_project_link_file_the_push_writes_is_not_attributed(tmp_path):
    """quiz@d4e537d traces 899d5992, c76bb2a7: the 8 'human' lines were .besser/project.json (6) and
    .gitattributes (2), both written by the push after the state was saved."""
    root = str(tmp_path)
    _write(root, "main.py", "x\n")
    _record(root)
    _write(root, ".besser/project.json", '{\n  "projectId": "p"\n}\n')
    at.seed_attribution(root)
    state = at.AttributionState.load(root)
    assert ".besser/project.json" not in state.files


def test_lines_the_push_appends_to_gitattributes_are_not_human_at_the_next_seed(tmp_path):
    """quiz@d4e537d: .gitattributes gained 2 'linguist-generated' lines at push and they read as human."""
    root = str(tmp_path)
    _write(root, ".gitattributes", "*.sh text eol=lf\n")
    _record(root)
    with at.harness_writes(root, at.PUSH_CONTRIBUTOR, create=False):
        _write(root, ".gitattributes", "*.sh text eol=lf\n/.agent-trace/** linguist-generated=true\n")
    at.seed_attribution(root)
    state = at.AttributionState.load(root)
    owners = [state.contributors[i] for i in state.files[".gitattributes"][1]]
    assert owners[0]["kind"] == at.KIND_AI
    assert owners[1]["kind"] == at.KIND_GENERATOR and owners[1]["generator"] == at.PUSH_CONTRIBUTOR


def test_a_push_of_a_run_without_a_state_does_not_create_one(tmp_path):
    """A state holding only the push's files would make every other line human at the next seed."""
    root = str(tmp_path)
    _write(root, "main.py", "x\n")
    with at.harness_writes(root, at.PUSH_CONTRIBUTOR, create=False):
        _write(root, "README.md", "# repo\n")
    assert not os.path.exists(os.path.join(root, at.ATTRIBUTION_FILENAME))


# -- G21 anchor ------------------------------------------------------------------


def test_the_state_names_its_run_base_commit_and_whole_file_hashes(tmp_path):
    """rectracker@9fd6ba6: 52 of 54 attributed paths were gone after a hand move, and the state
    did not say which run or commit it described."""
    root = str(tmp_path)
    _write(root, "main.py", "a\nb\n")
    _record(root)
    at.anchor_attribution(root, "run1", "a" * 40)
    with open(os.path.join(root, at.ATTRIBUTION_FILENAME), encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["run_id"] == "run1" and payload["base_commit_sha"] == "a" * 40
    assert payload["files_sha256"] == {"main.py": hashlib.sha256(b"a\nb\n").hexdigest()}
    assert at.AttributionState.load(root).anchor["run_id"] == "run1"
    # A later update describes another tree: the anchor goes with it.
    _write(root, "main.py", "a\nb\nc\n")
    at.reconcile_workspace(root, at.ai_contributor("m", "run2"))
    with open(os.path.join(root, at.ATTRIBUTION_FILENAME), encoding="utf-8") as handle:
        assert "run_id" not in json.load(handle)


# -- G22 agent output pushed by hand ---------------------------------------------


def test_agent_lines_that_lost_their_state_keep_the_author_their_trace_record_names(tmp_path):
    """quiz@8a840f4 -> @989fde5 -> @d4e537d: JerryAvatar.tsx (73 lines, ai run a9fcc47f) lost its
    state entry in a hand push and became human 73, though the trace content_hash matched."""
    root = str(tmp_path)
    _write(root, "src/Jerry.tsx", "l1\nl2\nl3\n")
    _write(root, "src/App.tsx", "app\n")
    _, record = _record(root, run_id="a9fcc47f")
    at.write_trace_record(root, record, "a9fcc47f")
    # A hand push carried a state without the file.
    state = at.AttributionState.load(root)
    del state.files["src/Jerry.tsx"]
    state.save(root)
    _write(root, "notes.md", "by hand\n")

    at.seed_attribution(root)
    state = at.AttributionState.load(root)
    (owner,) = {i for i in state.files["src/Jerry.tsx"][1]}
    assert state.contributors[owner] == {"kind": "ai", "model_id": "openai/gpt-4o", "run_id": "a9fcc47f",
                                         "matched_from_trace": "a9fcc47f"}
    assert _kinds(state, "notes.md") == ["human"]


def test_only_ranges_whose_content_still_matches_are_restored(tmp_path):
    root = str(tmp_path)
    _write(root, "a.py", "g\n")
    at.record_generated_files(root, ["a.py"], "django", "9.9.9")
    _write(root, "a.py", "g\nai\n")
    _, record = _record(root, run_id="r1")
    at.write_trace_record(root, record, "r1")
    at.discard_attribution(root)
    _write(root, "a.py", "g\nAI\n")          # a person changed the model's line
    at.seed_attribution(root)
    state = at.AttributionState.load(root)
    first, second = (state.contributors[i] for i in state.files["a.py"][1])
    assert first == {"kind": "generator", "generator": "django", "besser_version": "9.9.9",
                     "matched_from_trace": "r1"}
    assert second == {"kind": "unknown"}


def test_a_range_credited_to_another_ai_tool_or_a_named_person_keeps_that_author(tmp_path):
    """Review of #858: a range an earlier record credits to another AI tool came back as BESSER's own
    ai with no model, and a named person's range lost the login."""
    root = str(tmp_path)
    _write(root, "claude.py", "c\n")
    _write(root, "ben.py", "b\n")
    claude = {"kind": "ai_external", "tool": "claude", "login": "ben"}
    at.reconcile_workspace(root, claude, paths=["claude.py"])
    state = at.reconcile_workspace(root, {"kind": "human", "login": "ben"}, paths=["ben.py"])
    at.write_trace_record(root, at.build_trace_record(root, state, run_id="r1"), "r1")
    at.discard_attribution(root)

    at.seed_attribution(root)
    state = at.AttributionState.load(root)
    (tool,) = [state.contributors[i] for i in state.files["claude.py"][1]]
    (person,) = [state.contributors[i] for i in state.files["ben.py"][1]]
    assert tool == {**claude, "matched_from_trace": "r1"}
    assert person == {"kind": "human", "login": "ben", "matched_from_trace": "r1"}


# -- G25 / G26 bytes, files and what is not attributed ----------------------------


def test_bytes_and_files_per_author_sit_next_to_lines(tmp_path):
    """pockindle frontend/src/style.css: 10,813 bytes on 1 line weighed as much as a one-line import."""
    root = str(tmp_path)
    _write(root, "gen.py", "g\n")
    at.record_generated_files(root, ["gen.py"], "django")
    _write(root, "style.css", "x" * 99 + "\n")
    _write(root, "gen.py", "g\nai\n")
    _, record = _record(root)
    meta = _meta(record)
    assert meta["bytes"]["ai"] == 100 + 3 and meta["bytes"]["generator"] == 2
    assert meta["files"]["ai"] == 1 and meta["files"]["mixed"] == 1 and meta["files"]["generator"] == 0


def test_binary_and_oversized_files_are_listed_with_their_creator_and_bytes(tmp_path, monkeypatch):
    """teachvideo@664bc14: six 2,160,788-byte mp3s and a 1,291,815-byte mp4 (source 'llm') were in no share."""
    monkeypatch.setattr(at, "_MAX_FILE_BYTES", 64)
    root = str(tmp_path)
    _write(root, "main.py", "x\n")
    with open(os.path.join(root, "clip.mp4"), "wb") as handle:
        handle.write(b"\x00\x01" * 10)
    _write(root, "big.json", "1\n" * 40)
    _, record = _record(root, creators={"clip.mp4": "llm", "big.json": "generator"})
    meta = _meta(record)
    assert meta["not_attributed"] == [
        {"path": "big.json", "bytes": 80, "reason": "too_large", "creator": "generator"},
        {"path": "clip.mp4", "bytes": 20, "reason": "binary", "creator": "ai"},
    ]
    assert meta["bytes"]["ai"] == 2 + 20 and meta["bytes"]["generator"] == 80
    assert meta["files"]["ai"] == 2 and meta["files"]["generator"] == 1


def test_an_oversized_lock_file_counts_for_the_package_manager_not_the_llm(tmp_path, monkeypatch):
    """Review of 00ba6fe70: a 3,028,903-byte frontend/package-lock.json, 'llm' in output_files, put all its
    bytes and its file under ai, the G18 skew back in bytes."""
    monkeypatch.setattr(at, "_MAX_FILE_BYTES", 64)
    root = str(tmp_path)
    _write(root, "frontend/package-lock.json", '{\n  "a": 1\n}\n' * 20)
    _, record = _record(root, creators={"frontend/package-lock.json": "llm"})
    meta = _meta(record)
    assert meta["not_attributed"][0]["creator"] == at.KIND_PACKAGE_MANAGER
    assert meta["bytes"]["ai"] == 0 and meta["files"]["ai"] == 0
    assert meta["files"]["package_manager"] == 1


def test_a_seeded_binary_the_run_did_not_write_is_not_the_llms(tmp_path):
    """Review of 00ba6fe70: a modify run seeded from GitHub lists a person's image as 'llm' in output_files,
    and it was credited to ai in bytes, files and not_attributed."""
    root = str(tmp_path)
    _write(root, "main.py", "x\n")
    for name in ("logo.png", "chart.png"):
        with open(os.path.join(root, name), "wb") as handle:
            handle.write(b"\x89PNG\x00\x01")
    creators = at.creators_from_output_files([
        {"path": "logo.png", "source": "llm", "seeded": True},
        {"path": "chart.png", "source": "llm"},
        "not an entry",
    ])
    _, record = _record(root, creators=creators)
    by_path = {f["path"]: f["creator"] for f in _meta(record)["not_attributed"]}
    assert by_path == {"logo.png": at.KIND_UNKNOWN, "chart.png": at.KIND_AI}


# -- G27 moves ----------------------------------------------------------------


def test_a_file_moved_by_hand_keeps_its_authors(tmp_path):
    """rectracker@9fd6ba6: 48 R100 renames out of web_app/; the seed would credit the new paths to human."""
    root = str(tmp_path)
    _write(root, "web_app/frontend/a.js", "g\nai\n")
    at.record_generated_files(root, ["web_app/frontend/a.js"], "react")
    _write(root, "web_app/frontend/a.js", "g\nai2\n")
    _record(root)
    os.makedirs(os.path.join(root, "frontend"))
    os.rename(os.path.join(root, "web_app/frontend/a.js"), os.path.join(root, "frontend/a.js"))
    at.seed_attribution(root)
    state = at.AttributionState.load(root)
    assert _kinds(state, "frontend/a.js") == ["generator", "ai"]
    _, record = _record(root, run_id="run2")
    entry = next(f for f in record["files"] if f["path"] == "frontend/a.js")
    assert entry["moved_from"] == "web_app/frontend/a.js"


# -- G28 generator marker --------------------------------------------------------


def test_generator_ranges_carry_a_namespaced_generator_marker(tmp_path):
    """All 4 repos: every generator range has type 'unknown' while metadata.lines reports unknown: 0."""
    root = str(tmp_path)
    _write(root, "gen.py", "g\n")
    at.record_generated_files(root, ["gen.py"], "django", "9.9.9")
    _, record = _record(root)
    (conversation,) = _conversations(record, "gen.py")
    assert conversation["contributor"]["type"] == "unknown"
    assert conversation["contributor"][at.METADATA_KEY] == {
        "kind": "generator", "generator": "django", "besser_version": "9.9.9"}


# -- G29 churn ----------------------------------------------------------------


def test_a_run_records_what_it_added_and_removed_by_author(tmp_path):
    """A run that rewrites lines looked the same as one that adds them: the state keeps only survivors."""
    root = str(tmp_path)
    _write(root, "a.py", "g1\ng2\ng3\n")
    _write(root, "gone.py", "x\n")
    at.record_generated_files(root, ["a.py", "gone.py"], "django")
    at.seed_attribution(root)           # the run starts here
    _write(root, "a.py", "g1\nnew\n")
    os.remove(os.path.join(root, "gone.py"))
    _write(root, "b.py", "b1\nb2\n")
    _, record = _record(root, run_id="run2", before=at.load_start_state(root))
    churn = _meta(record)["churn"]
    assert churn["added"]["ai"] == 3 and churn["removed_from"]["generator"] == 3
    assert (churn["files_added"], churn["files_deleted"], churn["files_modified"]) == (1, 1, 1)


# -- G30 status ---------------------------------------------------------------


def test_the_seed_says_when_it_reset_or_ignored_the_state(tmp_path):
    root = str(tmp_path)
    _write(root, "main.py", "x\n")
    assert at.seed_attribution_status(root)["status"] == "reset_unknown"
    _write(root, at.ATTRIBUTION_FILENAME, "not json")
    status = at.seed_attribution_status(root)
    assert status["status"] == "untrusted_state" and root not in status["reason"]
    _record(root)
    at.anchor_attribution(root, "run1")
    assert at.seed_attribution_status(root) == {"status": "ok", "reason": None, "previous_state_run_id": "run1"}


# -- G20 named authors ---------------------------------------------------------


def test_lines_a_named_commit_changed_are_credited_to_its_author(tmp_path):
    """Hand edits between two runs went to one anonymous {kind: human}, though the import lists the commits."""
    root = str(tmp_path)
    _write(root, "a.py", "x\n")
    _write(root, "b.py", "y\n")
    _record(root)
    _write(root, "a.py", "x\nperson\n")
    _write(root, "b.py", "y\ntool\n")
    _write(root, "c.py", "both\n")
    commits = [
        {"sha": "1" * 40, "committed_at": "2026-11-01T10:00:00Z",
         "contributor": {"kind": "human", "login": "ana"}, "files": ["a.py", "c.py"]},
        {"sha": "2" * 40, "committed_at": "2026-11-02T10:00:00Z",
         "contributor": {"kind": "ai_external", "tool": "claude", "login": "ana"}, "files": ["b.py", "c.py"]},
    ]
    at.seed_attribution(root, authors=at.authors_from_commits(commits))
    state = at.AttributionState.load(root)
    assert state.contributors[state.files["a.py"][1][1]] == {
        "kind": "human", "login": "ana", "commit_sha": "1" * 40, "committed_at": "2026-11-01T10:00:00Z"}
    assert state.contributors[state.files["b.py"][1][1]]["kind"] == "ai_external"
    assert state.contributors[state.files["c.py"][1][0]] == {"kind": "human"}   # two authors: not guessed
    _, record = _record(root, run_id="run2")
    assert _meta(record)["lines"]["ai_external"] == 1
