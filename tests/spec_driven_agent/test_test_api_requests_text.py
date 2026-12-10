"""A test_api ``requests`` array sent as text that is not valid JSON is named as such.

Campaign 2026-12-09, run b02-a2skip (6678ab94602548f4bad6009661f38e89): one
test_api call (scenario ``resolutions-full-flow``) failed with "request 0 must
be an object"; its traced ``requests`` was a string starting
``[{"method": "POST", ...``. The provider layer decodes a stringified array
only when it parses; otherwise the string stays, the executor wraps a lone
value for an array as ``[value]``, and the probe then reports the wrapped
string as request 0. That names the wrong problem. The full string was not
kept, so the invalid JSON here is a stand-in with a trailing comma.
"""

import json
from types import SimpleNamespace

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import get_tools_for
from besser.spec_driven_agent.providers.tool_input import normalize_tool_blocks
from besser.spec_driven_agent.validation.api_probe import probe_api_scenario

TEXT = ('[{"method": "POST", "path": "/resolution/", "json": {"goal": 1, "note": "first",}}, '
        '{"method": "GET", "path": "/resolution/"}]')


def _executor(tmp_path, calls):
    executor = ToolExecutor(workspace=str(tmp_path))

    def tester(args):
        calls.append(args)
        return probe_api_scenario(str(tmp_path), args["requests"])

    executor.api_tester = tester
    return executor


def _call(arguments):
    block = SimpleNamespace(type="tool_use", id="call-1", name="test_api", input=arguments)
    return normalize_tool_blocks([block], get_tools_for(allow_shell=True))[0]


def test_requests_text_that_is_not_json_is_reported_with_the_parse_error(tmp_path):
    calls = []
    block = _call({"scenario_id": "resolutions-full-flow", "requests": TEXT})
    assert block.input["requests"] == TEXT  # the provider layer could not decode it

    error = json.loads(_executor(tmp_path, calls).execute(block.name, block.input))["error"]

    assert "must be an object" not in error
    assert "not valid JSON" in error
    position = TEXT.index("}}")  # the trailing comma makes the parser stop here
    assert f"char {position}" in error
    assert '"first",}}' in error  # the excerpt is taken where the parser stopped
    assert not calls  # nothing ran


def test_the_excerpt_is_short(tmp_path):
    text = "[" + ", ".join(['{"method": "GET", "path": "/item/"}'] * 50) + ", oops]"

    error = json.loads(_executor(tmp_path, []).execute(
        "test_api", {"scenario_id": "long", "requests": text}))["error"]

    assert "oops" in error
    assert len(error) < 600


def test_a_requests_array_still_reaches_the_tester(tmp_path):
    calls = []
    requests = [{"method": "GET", "path": "/item/"}]

    _executor(tmp_path, calls).execute("test_api", {"scenario_id": "ok", "requests": requests})

    assert calls and calls[0]["requests"] == requests
