"""Select disjoint pytest inputs for CI, leaving normal pytest discovery intact."""

from pathlib import Path
import subprocess
import sys

AGENT = Path("tests/spec_driven_agent")
AGENT_GROUPS = ("agent-1", "agent-2", "agent-3")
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
    if group == "other":
        return ["tests", f"--ignore={AGENT}", *(f"--ignore={path}" for path in QUICK)]

    # Spread adjacent (often related) modules across runners. Keep each file
    # intact for xdist's loadfile scheduler and its module-scoped fixtures.
    index = AGENT_GROUPS.index(group)
    files = sorted(path for path in AGENT.rglob("*.py")
                   if path.name.startswith("test_") or path.name.endswith("_test.py"))
    return [str(AGENT), *(f"--ignore={path}" for i, path in enumerate(files)
                          if i % len(AGENT_GROUPS) != index)]


if __name__ == "__main__":
    group, *extra = sys.argv[1:]
    args = [sys.executable, "-m", "pytest", *inputs(group), "-q", "--tb=short", "--durations=15"]
    if group != "quick" and "--collect-only" not in extra:
        args.extend(["-n", "auto", "--dist", "loadfile"])
    sys.exit(subprocess.call([*args, *extra]))
