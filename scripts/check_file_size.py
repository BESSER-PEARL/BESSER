"""File-size ratchet: a tracked .py file may not grow past MAX_LINES lines.

A file over the limit fails CI unless it is in ALLOWLIST, and an allowlisted
file may not grow past its recorded count: a split or a deletion lowers the
count (set the new one here), nothing raises it. Generated ANTLR lexers,
parsers, listeners and visitors are exempt.

Usage: python scripts/check_file_size.py
"""

import re
import subprocess
import sys
from pathlib import Path

# Above this, a module usually holds several jobs that belong in their own modules.
MAX_LINES = 1000

# Regenerated from the .g4 grammars, never edited by hand.
GENERATED = re.compile(r"^besser/BUML/notations/.*(Lexer|Parser|Listener|Visitor)\.py$")

# Files over MAX_LINES today, with their line count. Counts only go down; a
# file that falls to MAX_LINES or below leaves the list.
ALLOWLIST = {
    "besser/BUML/metamodel/action_language/action_language.py": 1510,
    "besser/BUML/metamodel/bpmn/bpmn.py": 1784,
    "besser/BUML/metamodel/deployment/deployment.py": 1006,
    "besser/BUML/metamodel/gui/dashboard.py": 1602,
    "besser/BUML/metamodel/gui/graphical_ui.py": 1739,
    "besser/BUML/metamodel/nn/neural_network.py": 5061,
    "besser/BUML/metamodel/state_machine/agent.py": 3272,
    "besser/BUML/metamodel/structural/structural.py": 3368,
    "besser/BUML/metamodel/traceability/traceability.py": 1828,
    "besser/BUML/metamodel/uml_deployment/uml_deployment.py": 1129,
    "besser/BUML/notations/kg_rdf/importer.py": 1778,
    "besser/BUML/notations/kg_to_buml/owl2uml/mapping.py": 1154,
    "besser/BUML/notations/kg_to_buml/preflight.py": 1224,
    "besser/BUML/notations/kg_to_buml/resolutions.py": 1149,
    "besser/BUML/notations/kg_to_buml/to_buml.py": 1014,
    "besser/BUML/notations/structuralDrawIO/structural_drawio_to_buml.py": 1170,
    "besser/generators/nn/tf/utils_tf.py": 1256,
    "besser/generators/nn/utils_nn.py": 2035,
    "besser/generators/react/page_builder.py": 1474,
    "besser/generators/react/serialization.py": 1895,
    "besser/spec_driven_agent/agent/compaction.py": 1036,
    "besser/spec_driven_agent/agent/prompt_builder.py": 1603,
    "besser/spec_driven_agent/agent/runbook.py": 1310,
    "besser/spec_driven_agent/agent/tool_executor.py": 3724,
    "besser/spec_driven_agent/pipeline/modify_run.py": 2383,
    "besser/spec_driven_agent/pipeline/orchestrator.py": 6442,
    "besser/spec_driven_agent/pipeline/phase3_repair.py": 2103,
    "besser/spec_driven_agent/pipeline/requirement_checks.py": 1394,
    "besser/spec_driven_agent/planning/gap_analyzer.py": 1674,
    "besser/spec_driven_agent/planning/requirements_ledger.py": 3747,
    "besser/spec_driven_agent/providers/llm_client.py": 3226,
    "besser/spec_driven_agent/repair/scaffold_repair.py": 1026,
    "besser/spec_driven_agent/state/agent_trace.py": 1331,
    "besser/spec_driven_agent/validation/acceptance.py": 1199,
    "besser/spec_driven_agent/validation/authorization_probe.py": 1066,
    "besser/spec_driven_agent/validation/constructibility.py": 2204,
    "besser/spec_driven_agent/validation/contract_checks.py": 1555,
    "besser/spec_driven_agent/validation/toolchain.py": 1303,
    "besser/spec_driven_agent/validation/write_diagnostics.py": 1270,
    "besser/utilities/buml_code_builder/gui_model_builder.py": 1534,
    "besser/utilities/web_modeling_editor/backend/routers/conversion_router.py": 1015,
    "besser/utilities/web_modeling_editor/backend/routers/github_deploy_api.py": 2377,
    "besser/utilities/web_modeling_editor/backend/routers/spec_driven_router.py": 1511,
    "besser/utilities/web_modeling_editor/backend/services/converters/buml_to_json/agent_diagram_converter.py": 1622,
    "besser/utilities/web_modeling_editor/backend/services/converters/buml_to_json/gui_diagram_converter.py": 1311,
    "besser/utilities/web_modeling_editor/backend/services/converters/json_to_buml/agent_diagram_processor.py": 1247,
    "besser/utilities/web_modeling_editor/backend/services/converters/json_to_buml/class_diagram_processor.py": 1250,
    "besser/utilities/web_modeling_editor/backend/services/converters/json_to_buml/gui_processors/component_parsers.py": 1353,
    "besser/utilities/web_modeling_editor/backend/services/converters/json_to_buml/nn_diagram_processor.py": 1989,
    "besser/utilities/web_modeling_editor/backend/services/deployment/github_service.py": 1618,
    "besser/utilities/web_modeling_editor/backend/services/spec_driven/github_sync.py": 1100,
    "besser/utilities/web_modeling_editor/backend/services/spec_driven/run_manager.py": 1254,
    "besser/utilities/web_modeling_editor/backend/services/spec_driven/runner.py": 4149,
    "tests/BUML/metamodel/structural/test_structural.py": 1332,
    "tests/BUML/notations/kg_to_buml/test_preflight.py": 1027,
    "tests/generators/agents/test_baf_a2a_integration.py": 1009,
    "tests/generators/docker_compose/test_docker_compose_generator.py": 1198,
    "tests/spec_driven_agent/test_authorization_probe.py": 1048,
    "tests/spec_driven_agent/test_constructibility_probe.py": 1023,
    "tests/spec_driven_agent/test_gap_analyzer.py": 1210,
    "tests/spec_driven_agent/test_modify_model_sync.py": 1045,
    "tests/spec_driven_agent/test_modify_requirement_scope.py": 1226,
    "tests/spec_driven_agent/test_openai_provider.py": 1144,
    "tests/spec_driven_agent/test_requirements_ledger.py": 1295,
    "tests/utilities/buml_code_builder/test_builders.py": 2345,
    "tests/utilities/web_modeling_editor/backend/services/converters/test_component_converters.py": 1030,
    "tests/utilities/web_modeling_editor/backend/services/converters/test_converter_roundtrip.py": 2784,
    "tests/utilities/web_modeling_editor/backend/spec_driven/test_durable_runs.py": 1027,
    "tests/utilities/web_modeling_editor/backend/spec_driven/test_run_record.py": 1054,
    "tests/utilities/web_modeling_editor/backend/test_api_integration.py": 2459,
    "tests/utilities/web_modeling_editor/backend/test_github_repo_sync.py": 1090,
    "tests/utilities/web_modeling_editor/backend/test_github_round_trip.py": 1795,
}

REPO_ROOT = Path(__file__).resolve().parents[1]


def tracked_python_files() -> list[str]:
    """The .py files git tracks, as repository-relative POSIX paths."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "*.py"], cwd=REPO_ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [path for path in listing.split("\0") if path and not GENERATED.match(path)]


def line_count(path: str) -> int:
    """Lines in the file, counted as ``wc -l`` does."""
    return (REPO_ROOT / path).read_bytes().count(b"\n")


def main() -> int:
    failures: list[str] = []
    notes: list[str] = []
    seen: set[str] = set()
    for path in tracked_python_files():
        lines = line_count(path)
        allowed = ALLOWLIST.get(path)
        if allowed is not None:
            seen.add(path)
        if lines <= MAX_LINES:
            if allowed is not None:
                notes.append(f"{path}: {lines} lines, within the limit: remove it from ALLOWLIST")
            continue
        if allowed is None:
            failures.append(f"{path}: {lines} lines, over the {MAX_LINES}-line limit; split it")
        elif lines > allowed:
            failures.append(f"{path}: grew from {allowed} to {lines} lines; allowlisted files may only shrink")
        elif lines < allowed:
            notes.append(f"{path}: {lines} lines: lower its ALLOWLIST count from {allowed}")
    for path in sorted(set(ALLOWLIST) - seen):
        notes.append(f"{path}: no longer tracked: remove it from ALLOWLIST")

    for note in notes:
        print(f"note: {note}")
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        return 1
    print(f"OK: no tracked .py file over {MAX_LINES} lines outside the allowlist ({len(ALLOWLIST)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
