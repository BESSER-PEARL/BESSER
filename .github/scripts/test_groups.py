"""Select disjoint pytest inputs for CI, leaving normal pytest discovery intact."""

from pathlib import Path
import subprocess
import sys

AGENT = Path("tests/spec_driven_agent")
CLI = Path("tests/cli")
# Over half the time of the remaining suite: together they ran into the 20 minutes a job has.
BACKEND = Path("tests/generators/backend")
AGENT_GROUPS = ("agent-1", "agent-2", "agent-3")
# CI run 49520545701 put both the 120-class scenarios and the five-step
# CRM workflow in the same job. Keep these expensive files on different runners
# even when new files change the sorted order.
HEAVY_MODULES = {
    "test_ui_screen_check.py": "agent-1",
    "test_benchmark_crm.py": "agent-2",
    "test_harness_context.py": "agent-3",
}
QUICK = (
    "tests/BUML/metamodel/structural/test_collection_edits.py",
    "tests/BUML/metamodel/structural/test_relationship_edits.py",
    "tests/BUML/metamodel/structural/test_role_names.py",
    "tests/generators/python/test_member_transfers.py",
    "tests/workflows/test_generation_workflows.py",
)


def inputs(group):
    if group == "quick":
        return QUICK
    if group == "cli":
        return [str(CLI)]
    if group == "backend":
        return [str(BACKEND)]
    if group == "other":
        return ["tests", f"--ignore={AGENT}", f"--ignore={CLI}", f"--ignore={BACKEND}", *(f"--ignore={path}" for path in QUICK)]

    # Spread adjacent (often related) modules across runners. Keep each file
    # intact for xdist's loadfile scheduler and its module-scoped fixtures.
    if group not in AGENT_GROUPS:
        raise ValueError(f"Unknown test group: {group}")
    files = sorted(path for path in AGENT.rglob("*.py")
                   if path.name.startswith("test_") or path.name.endswith("_test.py"))
    paths = [str(AGENT)]
    for i, path in enumerate(files):
        assigned = HEAVY_MODULES.get(path.name, AGENT_GROUPS[i % len(AGENT_GROUPS)])
        if assigned != group:
            paths.append(f"--ignore={path}")
    return paths


if __name__ == "__main__":
    group, *extra = sys.argv[1:]
    args = [sys.executable, "-m", "pytest", *inputs(group), "-q", "--tb=short", "--durations=0", "--durations-min=1"]
    if group != "quick" and "--collect-only" not in extra:
        args.extend(["-n", "auto", "--dist", "loadfile"])
    sys.exit(subprocess.call([*args, *extra]))
