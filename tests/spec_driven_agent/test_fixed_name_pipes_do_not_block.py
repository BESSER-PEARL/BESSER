"""A check that opens a workspace file by a fixed or reported name is not held up by what stands there.

A named pipe under that name blocks ``open()`` until something writes to it, and nothing can cancel
it: the run keeps its place on the server. A link is followed out of the workspace. Both count as no file.
"""
import json
import os
import sys
import threading

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.pipeline.repair_scope import _aliases
from besser.spec_driven_agent.validation import toolchain
from besser.spec_driven_agent.validation.issues import ValidationIssue

pytestmark = pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "mkfifo"),
                                reason="needs POSIX pipes and links")

_ANDROID = 'plugins { id("com.android.application") }\n'
_GRADLE = 'dependencies { implementation("org.x:y:1") }\n'
_POM = "<project><dependency><groupId>org.x</groupId></dependency></project>"
_TSCONFIG = json.dumps({"compilerOptions": {"paths": {"@/*": ["src/*"]}}})


def _excerpts(folder):
    run = LLMOrchestrator.__new__(LLMOrchestrator)
    run.output_dir = folder
    return bool(run._excerpts_for([ValidationIssue("blocker", "syntax error in app.py line 1")]))


# reader -> (the file it opens, a content it finds something in, the reader)
READERS = {
    "android gradle.kts": ("build.gradle.kts", _ANDROID, toolchain._is_android_module),
    "android gradle": ("build.gradle", _ANDROID, toolchain._is_android_module),
    "kotlin gradle.kts": ("build.gradle.kts", _GRADLE, toolchain._kotlin_module_has_external_deps),
    "kotlin gradle": ("build.gradle", _GRADLE, toolchain._kotlin_module_has_external_deps),
    "kotlin pom": ("pom.xml", _POM, toolchain._kotlin_module_has_external_deps),
    "tsconfig": ("tsconfig.json", _TSCONFIG, lambda folder: bool(_aliases(folder, ""))),
    "jsconfig": ("jsconfig.json", _TSCONFIG, lambda folder: bool(_aliases(folder, ""))),
    "blocker excerpt": ("app.py", "x = (\n", _excerpts),
}


def _finishes(work, pipe=None):
    """``work()``'s result; fails when it is still running after a while."""
    result = []
    thread = threading.Thread(target=lambda: result.append(work()), daemon=True)
    thread.start()
    thread.join(5)
    blocked = thread.is_alive()
    if blocked and pipe is not None:
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))  # lets the blocked open() go
        thread.join(5)
    assert not blocked, "the reader waits for the other end of the pipe"
    return result[0]


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_pipe_is_no_file(tmp_path, reader):
    name, _content, read = READERS[reader]
    os.mkfifo(tmp_path / name)
    assert _finishes(lambda: read(str(tmp_path)), tmp_path / name) is False


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_link_out_of_the_workspace_is_no_file(tmp_path, reader):
    name, content, read = READERS[reader]
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "outside").write_text(content, encoding="utf-8")
    os.symlink(tmp_path / "outside", workspace / name)
    assert read(str(workspace)) is False


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_plain_file_is_read(tmp_path, reader):
    name, content, read = READERS[reader]
    (tmp_path / name).write_text(content, encoding="utf-8")
    assert read(str(tmp_path)) is True
