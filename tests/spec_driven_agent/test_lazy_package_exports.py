"""Small submodule imports should not initialize the generation pipeline."""

import subprocess
import sys


def test_sandbox_import_defers_pipeline_and_package_exports_still_resolve():
    subprocess.run([sys.executable, "-c", """
import sys
import besser.spec_driven_agent as agent
from besser.spec_driven_agent.execution import sandbox
assert 'besser.spec_driven_agent.generator' not in sys.modules
assert 'besser.spec_driven_agent.pipeline.orchestrator' not in sys.modules
assert set(agent.__all__) <= set(dir(agent))
from besser.spec_driven_agent import LLMGenerator
from besser.spec_driven_agent.generator import LLMGenerator as implementation
from besser.spec_driven_agent.providers import llm_client
assert LLMGenerator is implementation
for name in agent.__all__:
    if name != 'LLMGenerator':
        assert getattr(agent, name) is getattr(llm_client, name)
"""], check=True)
