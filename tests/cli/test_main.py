"""The ``besser`` entry points, ``--version``, ``--help`` and usage errors."""

import argparse
import configparser
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from besser.cli import commands
from besser.cli.main import build_parser, main
from besser.cli.output import NORMAL, set_verbosity, stdout_to_stderr
from besser.utilities.provenance import get_besser_version
from tests.cli.conftest import INVALID_MODEL, LIBRARY_MODEL, WARNING_MODEL

NOISY_MODEL = 'print("loading the model")\n' + WARNING_MODEL

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_besser_console_script_is_registered():
    setup_cfg = configparser.ConfigParser()
    setup_cfg.read(REPO_ROOT / "setup.cfg", encoding="utf-8")
    scripts = dict(
        line.split(" = ") for line in setup_cfg["options.entry_points"]["console_scripts"].strip().splitlines()
    )
    module_name, _, function_name = scripts["besser"].partition(":")

    assert getattr(importlib.import_module(module_name), function_name) is main


def test_version(besser):
    run = besser("--version")

    assert run.returncode == 0
    assert run.stdout == f"besser {get_besser_version()}\n"


def test_version_as_json(besser):
    result = besser("--version", "--json").json

    assert result["ok"] is True and result["version"] == get_besser_version()


def _says_what_is_executed(help_text):
    text = " ".join(help_text.split())
    return ("is Python code and is EXECUTED" in text and "the project's own generators" in text
            and "'besser model' loads the model.py of the folder unless besser.toml has a top-level 'model', and "
                "'besser init' does when there is no besser.toml" in text)


def test_help_says_that_python_models_and_own_generators_are_executed(besser):
    run = besser("--help")

    assert run.returncode == 0
    assert _says_what_is_executed(run.stdout)
    for command in ("new", "validate", "info", "generators", "generate", "regenerate", "convert"):
        assert f"\n    {command} " in run.stdout


@pytest.mark.parametrize("command", ["validate", "info", "model", "generate", "regenerate", "build", "apply",
                                     "convert"])
def test_the_help_of_a_command_that_loads_a_model_says_it_too(besser, command):
    assert _says_what_is_executed(besser(command, "--help").stdout)


@pytest.mark.parametrize("command, executed", [
    (["init"], True), (["model", "add-class", "Shelf"], True),
    (["validate"], False), (["validate", "."], False), (["guide"], False), (["generators"], False),
    (["new", "second.py"], False), (["build"], False),
])
def test_only_init_and_model_execute_the_model_py_of_the_folder_unnamed(besser, write, tmp_path, command, executed):
    """As the help and CLAUDE.md say."""
    write("model.py", LIBRARY_MODEL + '\nopen("ran", "w").close()\n')
    besser(*command)
    assert (tmp_path / "ran").exists() is executed


def test_no_command_is_a_usage_error(besser):
    run = besser()

    assert run.returncode == 2
    assert run.stdout == "" and "error: a command is required" in run.stderr


def test_an_unknown_command_is_a_usage_error(besser):
    run = besser("frobnicate")

    assert run.returncode == 2
    assert "invalid choice: 'frobnicate'" in run.stderr


def test_a_usage_error_is_json_with_the_json_option(besser):
    run = besser("--json", "info")

    assert run.returncode == 2
    assert run.json["ok"] is False and run.json["files"] == [] and run.json["warnings"] == []
    assert "the following arguments are required: model" in run.json["errors"][0]


def test_the_json_option_goes_before_or_after_the_command(besser, model):
    assert besser("--json", "validate", model).json == besser("validate", model, "--json").json


def test_the_json_option_is_not_taken_from_an_argument_value(besser):
    run = besser("validate", "--", "--json")

    assert run.returncode == 2
    assert "error: --json: no such file" in run.stderr


def test_an_unexpected_error_exits_1_with_valid_json_and_a_traceback(monkeypatch, capsys):
    def broken():
        raise RuntimeError("a defect")
    monkeypatch.setattr(commands, "generators", broken)

    assert main(["generators", "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["errors"] == ["unexpected RuntimeError: a defect"]
    assert "Traceback" in captured.err


def test_output_of_a_model_or_generator_and_of_its_child_processes_goes_to_standard_error(capfd):
    set_verbosity(NORMAL)  # as a run on a terminal; terse output, as an earlier main() may leave it, drops it
    with stdout_to_stderr():
        print("printed by a generator")
        subprocess.run([sys.executable, "-c", "print('printed by its child process')"], check=True)
    print("the result")

    captured = capfd.readouterr()
    assert captured.out == "the result\n"
    assert "printed by a generator" in captured.err and "printed by its child process" in captured.err


def test_quiet_prints_no_report_no_warning_and_nothing_the_model_prints(besser, write):
    write("noisy.py", NOISY_MODEL)
    plain = besser("generate", "python", "noisy.py", "-o", "plain")
    quiet = besser("generate", "python", "noisy.py", "-o", "quiet", "--quiet")

    assert plain.returncode == 0 and "Generated 1 file" in plain.stdout
    assert "loading the model" in plain.stderr and "warning: " in plain.stderr
    assert quiet.returncode == 0
    assert quiet.stdout == "" and quiet.stderr == ""


def test_quiet_still_prints_the_errors(besser, write):
    run = besser("-q", "validate", write("noisy.py", NOISY_MODEL), "missing.py", write("broken.py", INVALID_MODEL))

    assert run.returncode == 2 and run.stdout == ""
    errors = run.stderr.splitlines()
    assert errors[0] == "error: missing.py: no such file"
    assert errors[1].startswith("error: broken.py: broken_model: Attribute 'title' of class 'Book' has type 'Text'")
    assert len(errors) == 2


def test_quiet_leaves_the_json_object_whole(besser, write):
    run = besser("validate", write("noisy.py", NOISY_MODEL), "--json", "--quiet")

    assert run.returncode == 0 and run.stderr == ""
    assert len(run.json["warnings"]) == 1


def test_verbose_prints_the_traceback_of_a_model_file_that_raises(besser, write):
    write("crash.py", "def build():\n    raise RuntimeError('no')\n\nbuild()\n")
    plain = besser("validate", "crash.py")
    verbose = besser("validate", "crash.py", "--verbose")

    assert plain.stderr == "error: crash.py: line 2: RuntimeError: no\n"
    assert verbose.returncode == 2
    assert "Traceback (most recent call last):" in verbose.stderr and "in build" in verbose.stderr
    assert verbose.stderr.endswith("error: crash.py: line 2: RuntimeError: no\n")


def test_verbose_prints_the_traceback_of_a_generator_that_raises(monkeypatch, tmp_path, capsys):
    def broken_generator(*args, **kwargs):
        raise RuntimeError("template missing")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "library.py").write_text(LIBRARY_MODEL, encoding="utf-8")
    monkeypatch.setattr(commands, "run_generator", broken_generator)

    status = main(["-v", "generate", "python", "library.py", "-o", "out", "--json"])
    captured = capsys.readouterr()

    assert status == 1
    assert json.loads(captured.out)["errors"] == ["the 'python' generator failed: RuntimeError: template missing"]
    assert "Traceback (most recent call last):" in captured.err and "in broken_generator" in captured.err


def test_quiet_and_verbose_together_is_a_usage_error(besser, model):
    run = besser("validate", model, "--quiet", "--verbose")

    assert run.returncode == 2
    assert run.stderr == "error: --quiet and --verbose cannot be combined (see 'besser --help')\n"


@pytest.mark.parametrize("args", [["--version"], ["completion", "bash"], ["generators"], ["info", "library.py"]],
                         ids=["version", "completion", "generators", "info"])
def test_quiet_keeps_the_output_that_is_the_result(besser, model, args):
    plain = besser(*args)
    quiet = besser(*args, "-q")

    assert quiet.returncode == plain.returncode == 0
    assert quiet.stdout == plain.stdout != ""
    assert quiet.stderr == ""


def test_quiet_eval_of_the_completion_script_defines_the_function(besser):
    script = besser("completion", "bash", "-q").stdout

    assert "complete -F _besser besser" in script


def test_quiet_with_strict_prints_the_warnings_that_fail_the_run(besser, write):
    run = besser("validate", write("warn.py", WARNING_MODEL), "--strict", "-q")

    assert run.returncode == 1 and run.stdout == ""
    first, *rest = run.stderr.splitlines()
    assert first == "error: 1 warning (--strict)"
    assert len(rest) == 1 and rest[0].startswith("warning: library_model: ") and "Shelf" in rest[0]


@pytest.mark.parametrize("flag", ["-q", "-v", "--json"])
def test_version_takes_the_common_options(besser, flag):
    run = besser("--version", flag)

    assert run.returncode == 0 and run.stderr == ""
    if flag == "--json":
        assert run.json["command"] == "version" and run.json["version"] == get_besser_version()
    else:
        assert run.stdout == f"besser {get_besser_version()}\n"


@pytest.mark.parametrize(("args", "command"), [
    (["generate", "python", "m.py", "-o", "out", "--keep-edits", "--force"], "generate"),
    (["validate", "m.py", "-q", "-v"], "validate"),
    (["--version", "-q", "-v"], "version"),
    (["validate"], "validate"),
    (["generate", "python", "m.py", "-o", "out", "--adopt"], "generate"),
    (["--bogus"], ""),
])
def test_a_usage_error_names_the_command_it_is_about(besser, args, command):
    run = besser(*args, "--json")

    assert run.returncode == 2
    assert run.json["ok"] is False and run.json["command"] == command


def test_an_unknown_option_of_a_command_points_to_the_command_help(besser):
    run = besser("generate", "python", "m.py", "-o", "out", "--adopt")

    assert run.returncode == 2
    assert run.stderr == "error: unrecognized arguments: --adopt (see 'besser generate --help')\n"


def test_a_run_does_not_import_the_mcp_server():
    """It builds the tools from every generator class: loading it on each run made every command slow."""
    probe = ("import sys; from besser.cli.main import main; main(['--version']); "
             "print('besser.cli.mcp_server' in sys.modules, 'besser.generators.django' in sys.modules)")
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, timeout=120)

    assert run.stdout.splitlines()[-1] == "False False"


@pytest.mark.parametrize(("command", "unneeded"), [
    ("validate", {"pygit2", "jinja2", "yaml", "requests", "importlib.metadata"}),
    ("info", {"pygit2", "requests", "importlib.metadata"}),
    ("generators", {"pygit2", "requests", "rdflib", "pydantic"}),
])
def test_a_command_does_not_load_the_packages_it_has_no_use_for(command, unneeded, model, tmp_path):
    """A coding agent runs dozens of commands a session, and each pays for what it imports."""
    arguments = [command] if command == "generators" else [command, model]
    probe = (f"import sys; from besser.cli.main import main; main({arguments!r}); "
             f"print(sorted({unneeded!r} & (set(sys.modules) - before)))")
    run = subprocess.run([sys.executable, "-c", f"import sys; before = set(sys.modules); {probe}"], cwd=tmp_path,
                         capture_output=True, text=True, check=True, timeout=120)

    assert run.stdout.splitlines()[-1] == "[]"


def test_json_is_one_line_off_a_terminal_and_indented_on_one(besser, monkeypatch, capsys):
    piped = besser("--version", "--json")
    assert piped.stdout.count("\n") == 1 and '"ok":true' in piped.stdout

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    main(["--version", "--json"])
    assert capsys.readouterr().out.startswith('{\n  "ok": true,\n')


def test_the_help_says_what_quiet_keeps_and_what_apply_exits_with(besser):
    quiet_listing = besser("new", "--list", "-q")
    missing_config = besser("apply")

    assert quiet_listing.stdout and "new --list" in besser("--help").stdout
    assert missing_config.returncode == 2 and "2 when besser.toml" in besser("apply", "--help").stdout


@pytest.mark.parametrize("args", [("schema", "domain"), ("generators", "--json")])
def test_a_reader_that_closes_the_pipe_early_gets_the_command_s_exit_status_and_no_traceback(tmp_path, args):
    # As 'besser schema domain | head -1': the reader is gone before besser writes.
    process = subprocess.Popen([sys.executable, "-m", "besser", *args], cwd=tmp_path, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env={**os.environ, "BESSER_OUTPUT": "full"})
    process.stdout.close()
    stderr = process.stderr.read().decode()
    process.wait(timeout=120)

    assert process.returncode == 0, stderr
    assert "BrokenPipeError" not in stderr and "Exception ignored" not in stderr


def test_ctrl_c_ends_a_command_with_one_line_not_a_traceback(monkeypatch, capsys):
    def stopped(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr("besser.cli.commands.generators", stopped)

    assert main(["generators", "--json"]) == 1
    printed = capsys.readouterr()
    assert json.loads(printed.out)["errors"] == ["stopped with Ctrl-C"] and json.loads(printed.out)["command"] == "generators"
    assert "Traceback" not in printed.err


@pytest.mark.parametrize("command", [
    ["model", "remove", "Book"], ["push", "ana/shop"], ["spec-driven", "run", "--spec", "An API", "-o", "app"],
])
def test_the_option_that_names_the_model_has_one_set_of_names(command):
    """Before, 'model' took -f and --file only, 'push' and 'spec-driven' --model only."""
    parsed = [vars(build_parser().parse_args([*command, option, "shop.py"])) for option in ("-f", "--file", "--model")]
    assert "shop.py" in parsed[0].values() and parsed[0] == parsed[1] == parsed[2]


def test_help_shows_the_commands_after_the_build_in_its_examples(besser):
    text = besser("--help").stdout
    for command in ("run", "view", "open", "push", "spec-driven"):
        assert f"\n  besser {command} " in text


def _parsers(parser):
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for subparser in action.choices.values():
                yield from _parsers(subparser)


def test_an_option_is_written_in_full(besser, model, tmp_path):
    run = besser("new", model, "--forc")
    assert run.returncode == 2 and "unrecognized arguments: --forc (see 'besser new --help')" in run.stderr
    assert (tmp_path / model).read_text(encoding="utf-8") == LIBRARY_MODEL
    assert all(not parser.allow_abbrev for parser in _parsers(build_parser()))


def test_a_left_over_word_of_an_operation_points_to_the_operation_help(besser, model):
    run = besser("model", "-f", model, "add-screen", "Book", "Author")
    assert run.returncode == 2
    assert run.stderr == "error: unrecognized arguments: Author (see 'besser model add-screen --help')\n"


def test_an_unknown_name_is_a_usage_error(besser, model):
    run = besser("info", model, "--class", "Bok")
    assert run.returncode == 2 and "has no class named 'Bok' (it has: Book, Library)" in run.stderr


def test_init_says_that_it_takes_a_folder(besser, model):
    run = besser("init", model)
    assert run.returncode == 2 and "is a file: init takes the project's folder" in run.stderr


def test_a_state_for_a_file_with_neither_an_agent_nor_a_state_machine(besser, model):
    run = besser("model", "-f", model, "add-state", "x")
    assert run.returncode == 2
    assert "besser model add-agent NAME or besser model add-state-machine NAME" in run.stderr
    # Another kind of model still starts in a file of its own.
    assert "besser new FILE --kind KIND" in besser("model", "-f", model, "add-element", "Task", "x").stderr


def test_a_model_without_classes_is_a_warning(besser, write):
    empty = write("empty.py", "from besser.BUML.metamodel.structural import DomainModel\nm = DomainModel(name='M')\n")
    for command in (("validate", empty), ("generate", "backend", empty, "-o", "out")):
        run = besser(*command)
        assert run.returncode == 0 and "it has no class" in run.stdout + run.stderr
