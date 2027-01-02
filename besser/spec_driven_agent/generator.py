"""
LLM-augmented code generator for BESSER.

Implements ``GeneratorInterface`` so it integrates seamlessly with the
rest of BESSER — same pattern as PythonGenerator, DjangoGenerator, etc.

The LLM has access to all BESSER generators as callable tools.  For parts
covered by existing generators, it calls them (reliable base code).  For
everything else, it writes code from scratch using the domain model.

Usage::

    from besser.spec_driven_agent import LLMGenerator

    # Minimal — just a model and instructions
    gen = LLMGenerator(
        model=domain_model,
        instructions="Build a FastAPI backend with JWT auth and PostgreSQL",
        api_key="sk-ant-...",
    )
    gen.generate()

    # Full — with GUI model, agent, and custom LLM model
    gen = LLMGenerator(
        model=domain_model,
        instructions="Build a full-stack web app with dark mode",
        api_key=os.environ["ANTHROPIC_API_KEY"],
        llm_model="claude-opus-4-20250514",
        gui_model=gui_model,
        agent_model=agent_model,
        agent_config=agent_config,
        output_dir="./my_app",
    )
    gen.generate()
"""

import logging
import os

from besser.generators import GeneratorInterface
from besser.spec_driven_agent.providers.llm_client import (
    LLMProvider,
    create_llm_client,
)
from besser.spec_driven_agent.pipeline.model_router import SecondModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.utilities.workspace_fs import walk_plain

logger = logging.getLogger(__name__)


class LLMGenerator(GeneratorInterface):
    """
    LLM-augmented code generator.

    Uses an LLM to orchestrate BESSER's deterministic generators
    and customize their output based on natural language instructions.

    Supports multiple LLM providers via the ``provider`` parameter:
    - ``"anthropic"`` (default) — Anthropic Claude models
    - ``"openai"`` — OpenAI GPT / o3 models (requires ``pip install openai``)
    - ``"mistral"`` — Mistral models via the OpenAI-compatible API
      (reuses the ``openai`` SDK; no extra dependency)
    - ``"nebius"`` — Nebius Token Factory open-weight models via its
      OpenAI-compatible API (reuses the ``openai`` SDK; fixed endpoint)

    For components where BESSER has a generator (FastAPI, Django, React, etc.),
    the LLM calls it to get reliable base code, then modifies the output.
    For components where no generator exists (NestJS, Next.js, custom frameworks),
    the LLM writes code from scratch using the domain model as specification.

    Args:
        model: The BUML domain model.
        instructions: Natural language description of what to build.
        api_key: API key for the selected provider (or set via environment variable).
        llm_model: Model ID (default depends on provider).
        provider: LLM provider to use: ``"anthropic"``, ``"openai"``,
            ``"mistral"``, or ``"nebius"``.
        gui_model: Optional GUI model (for the React/WebApp generators).
        agent_model: Optional agent model (for BAF generator).
        agent_config: Optional agent config dict.
        output_dir: Where to write generated files (default: ./output).
        max_turns: Maximum agent loop iterations (default: 50).
        max_cost_usd: Maximum estimated cost in USD before stopping (default: 5.0).
        max_runtime_seconds: Maximum wall-clock time in seconds (default: 1200 = 20 min).
        base_url: Custom API base URL (for gateways/proxies).
        allow_shell_tools: Give the LLM ``run_command``, which executes arbitrary shell commands in the output directory.
            **Off by default** — opt in only for a workspace you would run
            untrusted code in. The hosted deployment keeps this off.
        enable_toolchain_validation: Let validation shell out to ``tsc`` /
            ``cargo`` / ``kotlinc`` / ``javac`` when they are installed. Off by default;
            slower and dependent on what the host happens to have.
        simple_llm: A second, cheaper model for the simple steps of the run: a dict with ``provider``,
            ``llm_model``, ``api_key`` and ``base_url``, each as the argument of that name. Left out,
            the first model's provider picks its own cheap model for planning calls. Where it has one
            (Claude, OpenAI, Mistral), a second model usually makes the run cost more, not less.
    """

    def __init__(
        self,
        model=None,
        instructions: str = "",
        api_key: str | None = None,
        llm_model: str | None = None,
        provider: str = "anthropic",
        gui_model=None,
        agent_model=None,
        agent_config: dict | None = None,
        object_model=None,
        state_machines=None,
        quantum_circuit=None,
        output_dir: str | None = None,
        max_turns: int | None = None,
        max_cost_usd: float = 5.0,
        max_runtime_seconds: int = 1200,
        base_url: str | None = None,
        primary_kind: str | None = None,
        allow_shell_tools: bool = False,
        enable_toolchain_validation: bool = False,
        simple_llm: dict | None = None,
    ):
        # ``model`` (DomainModel) is optional — generation
        # can also be driven from a state machine, agent, GUI, object,
        # or quantum circuit alone. ``GeneratorInterface`` expects
        # SOMETHING in model slot, so when there is no domain model we
        # pass the first available alternative instead (primarily for
        # output_dir bookkeeping — the orchestrator never reads it).
        anchor_model = model or gui_model or agent_model or object_model or quantum_circuit
        if anchor_model is None and not state_machines:
            raise ValueError(
                "LLMGenerator requires at least one model — domain, gui, "
                "agent, object, quantum, or a non-empty state_machines list"
            )
        if anchor_model is None:
            anchor_model = state_machines[0] if isinstance(state_machines, (list, tuple)) else state_machines
        super().__init__(anchor_model, output_dir)
        # Preserve the "is there actually a DomainModel?" signal separately —
        # ``self.model`` may be pointing at any BUML artifact, so we
        # can't use it as the domain-model truth source downstream.
        self.domain_model = model
        self.instructions = instructions
        self.gui_model = gui_model
        self.agent_model = agent_model
        self.agent_config = agent_config
        self.object_model = object_model
        self.state_machines = state_machines
        self.quantum_circuit = quantum_circuit
        self.primary_kind = primary_kind
        # OFF unless the caller asks: run_command executes arbitrary shell commands in the workspace.
        self.allow_shell_tools = allow_shell_tools
        self.enable_toolchain_validation = enable_toolchain_validation
        self.max_turns = max_turns
        self.max_cost_usd = max_cost_usd
        self.max_runtime_seconds = max_runtime_seconds

        # Also personalizes a web app's agent: an OpenAI key, never one for another service.
        self._openai_api_key = api_key if provider == "openai" and not base_url else None

        # Create client via factory (handles API key resolution per provider)
        self.llm_client: LLMProvider = create_llm_client(
            provider=provider,
            api_key=api_key,
            model=llm_model,
            base_url=base_url,
        )
        try:
            self.simple_llm = SecondModel.create(**simple_llm) if simple_llm else None
        except ValueError as exc:
            raise type(exc)(f"simple_llm (the second model): {exc}") from exc

    def generate(self) -> str:
        """
        Run LLM-orchestrated code generation.

        The LLM analyzes the model and instructions, calls BESSER generators
        where applicable, and writes custom code for everything else.

        Returns:
            Path to the output directory containing all generated files.

        Raises:
            ValueError: If instructions are empty or output directory is empty after generation.
        """
        if not self.instructions or not self.instructions.strip():
            raise ValueError("Instructions cannot be empty")

        output = self.build_generation_dir()
        self._orchestrator = LLMOrchestrator(
            llm_client=self.llm_client,
            domain_model=self.domain_model,
            gui_model=self.gui_model,
            agent_model=self.agent_model,
            agent_config=self.agent_config,
            openai_api_key=self._openai_api_key,
            object_model=self.object_model,
            state_machines=self.state_machines,
            quantum_circuit=self.quantum_circuit,
            output_dir=output,
            max_turns=self.max_turns,
            max_cost_usd=self.max_cost_usd,
            max_runtime_seconds=self.max_runtime_seconds,
            primary_kind=self.primary_kind,
            allow_shell_tools=self.allow_shell_tools,
            enable_toolchain_validation=self.enable_toolchain_validation,
            simple_llm=self.simple_llm,
        )
        result = self._orchestrator.run(self.instructions)

        # Validate that something was actually generated
        generated_files = []
        for root, _, files in walk_plain(result):
            for f in files:
                if not f.startswith(".besser_"):
                    generated_files.append(os.path.relpath(os.path.join(root, f), result))

        if not generated_files:
            logger.warning("LLM generation produced no output files")

        logger.info(
            "LLM generation complete: %d files in %s",
            len(generated_files), result,
        )
        return result

    def fix_error(self, error_message: str) -> str:
        """
        Fix an error from running the generated code.

        Call this after ``generate()`` with the error/traceback from your
        terminal. The LLM analyzes it and either fixes the code or tells
        you what to do (e.g., "rebuild Docker", "reset database").

        Usage::

            gen = LLMGenerator(model=m, instructions="...")
            gen.generate()

            # User runs the app, gets an error
            response = gen.fix_error("ImportError: No module named 'auth'")
            print(response)  # "Fixed: added auth.py with JWT logic"

        Returns:
            The LLM's explanation of what it did or what you should do, or
            "Fix cycle stopped: <reason>" when the cost cap, the runtime cap,
            cancellation or a failed call ended the cycle first.

        Raises:
            InvalidApiKeyError: the provider rejected the API key.
        """
        if not hasattr(self, '_orchestrator') or self._orchestrator is None:
            raise RuntimeError("Call generate() first before fix_error()")
        return self._orchestrator.fix_error(error_message)
