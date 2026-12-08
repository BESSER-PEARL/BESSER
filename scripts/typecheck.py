"""Pyright ratchet: fail when the type errors in ``besser/`` rise above BASELINE.

Runs pyright with the ``[tool.pyright]`` settings of pyproject.toml (basic mode,
generated ANTLR files and templates excluded) and counts the errors. The count
may only go down: a change that adds an error fails; a change that removes some
should lower BASELINE to the new count in the same pull request.

The count depends on the pyright version and on the installed packages, so run
it the way CI does:

    pip install -e . -r besser/utilities/web_modeling_editor/backend/requirements.txt
    pip install pyright==1.1.408
    python scripts/typecheck.py
"""

import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

# Errors pyright 1.1.408 reports today (Python 3.11, CI's install). Only lower it.
# Raised once, from 3886 to 4330, by the merge of development 8.11.0: code written without this
# ratchet (the traceability metamodel alone has 192, development's new Spec-Driven and generator
# modules and its additions to the orchestrator mixins most of the rest). Raised again, to 4407, by
# the merge of 2026-12-02 (development's run records, personalization and Component profile code:
# runner.py +20, state/agent_trace.py +14, generators/gui/tts/openai.py +10, component_legacy.py +5, ...).
# Raised again, to 4494, by the merge of development 9.0.0 (2026-12-08): upstream's own v4 ports replaced
# this branch's typed ones (user_profile_utils.py +18, component_diagram_processor.py +10), and its
# Spec-Driven and OCL work (modify_run.py +15, runner.py +11, django_generator.py +5, phase3_repair.py +4,
# ocl/visitor.py +4, method_parameters.py +3, ...). Raised again, to 4495, by the merge of development
# e040700b6: its Spring work (spring_backend_generator.py +2, spring_entity_generator.py +1, the new
# spring_controller_test_generator.py +1) and findings (structural.py +1, element_ids.py +1,
# object_diagram_processor.py +1), less its v4 agent converter (agent_diagram_converter.py -6).
# Raised again, to 4619, by the merge of development e277c8e80 (#886, #900, #901, #902): its harness and
# modify-run code (modify_run.py +42, phase3_repair.py +40, runner.py +10, orchestrator.py and its mixins +9,
# tool_executor.py +5 net of the generator handlers it replaced, llm_client.py +5, edit_loop_guards.py +4, ...).
BASELINE = 4619

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_pyright() -> dict:
    """Pyright's JSON report for the project, run from the repository root."""
    pyright = shutil.which("pyright")
    if pyright is None:
        sys.exit("pyright is not installed: pip install pyright==1.1.408")
    # Pyright exits 1 when it finds errors; only a missing report is a failure.
    completed = subprocess.run(
        [pyright, "--outputjson"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        sys.exit(f"pyright did not produce a report:\n{completed.stdout}\n{completed.stderr}")


def main() -> int:
    report = run_pyright()
    errors = [d for d in report["generalDiagnostics"] if d["severity"] == "error"]
    count = len(errors)
    by_rule = Counter(d.get("rule", "(no rule)") for d in errors)
    print(f"pyright {report.get('version', '?')}: {count} errors in "
          f"{report['summary']['filesAnalyzed']} files (baseline {BASELINE})")
    for rule, n in by_rule.most_common():
        print(f"  {n:6d}  {rule}")

    if count > BASELINE:
        print(f"\nFAIL: {count - BASELINE} new type error(s). Fix them; the baseline only goes down.")
        return 1
    if count < BASELINE:
        print(f"\n{BASELINE - count} fewer than the baseline: set BASELINE = {count} in scripts/typecheck.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
