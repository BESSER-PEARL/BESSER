"""The generator tools: one handler per BESSER generator the agent may call.

Each runs a deterministic generator on the run's models into its output folder, records the
files it wrote, and returns the modification guide for that generator's output. The registry
(``besser/generators/registry.py``) defines the tools; ``ToolExecutor._handlers`` maps them here.

Mixed into ``ToolExecutor``. Moved verbatim from ``tool_executor.py``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from besser.spec_driven_agent.pipeline.constants import _APPLICATION_OUTPUT_DIRS
from besser.spec_driven_agent.planning.agent_wiring import gui_uses_agent

if TYPE_CHECKING:
    from besser.BUML.metamodel.structural import DomainModel

logger = logging.getLogger(__name__)


class GeneratorToolsMixin:
    """The ``generate_*`` tool handlers of ``ToolExecutor``."""

    # Set by ToolExecutor (its __init__ or class body); declared here for the type checker only.
    domain_model: DomainModel | None
    gui_model: Any
    agent_model: Any
    agent_config: dict | None
    quantum_circuit: Any
    object_model: Any
    bpmn_model: Any
    nn_model: Any
    app_name: str | None
    _MODIFICATION_GUIDES: dict[str, str]

    if TYPE_CHECKING:
        def _require_domain_model(self, tool_name: str) -> dict | None: ...

        def _gen_dir(self, name: str) -> str: ...

        def _track_generated_files(self, directory: str, tool: str | None = None,
                                   generator: Any = None) -> list[dict]: ...

    def _gen_pydantic(self, args: dict) -> dict:
        err = self._require_domain_model("generate_pydantic")
        if err:
            return err
        from besser.generators.pydantic_classes import PydanticGenerator
        out = self._gen_dir("pydantic")
        generator = PydanticGenerator(
            model=self.domain_model, output_dir=out,
            backend=args.get("backend", False),
            nested_creations=args.get("nested_creations", False),
        )
        generator.generate()
        return {
            "status": "ok",
            "files": self._track_generated_files(out, "generate_pydantic", generator),
            "guide": self._MODIFICATION_GUIDES.get("generate_pydantic", ""),
        }

    def _gen_sqlalchemy(self, args: dict) -> dict:
        err = self._require_domain_model("generate_sqlalchemy")
        if err:
            return err
        from besser.generators.sql_alchemy import SQLAlchemyGenerator
        out = self._gen_dir("sqlalchemy")
        generator = SQLAlchemyGenerator(model=self.domain_model, output_dir=out)
        generator.generate(
            dbms=args.get("dbms", "sqlite")
        )
        return {
            "status": "ok",
            "files": self._track_generated_files(out, "generate_sqlalchemy", generator),
            "guide": self._MODIFICATION_GUIDES.get("generate_sqlalchemy", ""),
        }

    def _gen_fastapi_backend(self, args: dict) -> dict:
        err = self._require_domain_model("generate_fastapi_backend")
        if err:
            return err
        from besser.generators.backend import BackendGenerator
        out = self._gen_dir(_APPLICATION_OUTPUT_DIRS["generate_fastapi_backend"])
        generator = BackendGenerator(
            model=self.domain_model, output_dir=out,
            http_methods=args.get("http_methods", ["GET", "POST", "PUT", "DELETE"]),
        )
        generator.generate()
        return {
            "status": "ok",
            "files": self._track_generated_files(out, "generate_fastapi_backend", generator),
            "guide": self._MODIFICATION_GUIDES.get("generate_fastapi_backend", ""),
        }

    def _gen_django(self, args: dict) -> dict:
        err = self._require_domain_model("generate_django")
        if err:
            return err
        from besser.generators.django import DjangoGenerator
        out = self._gen_dir(_APPLICATION_OUTPUT_DIRS["generate_django"])
        generator = DjangoGenerator(
            model=self.domain_model,
            project_name=args.get("project_name", "myproject"),
            app_name=args.get("app_name", "myapp"),
            gui_model=self.gui_model, output_dir=out,
        )
        generator.generate()
        return {
            "status": "ok",
            "files": self._track_generated_files(out, "generate_django", generator),
            "guide": self._MODIFICATION_GUIDES.get("generate_django", ""),
        }

    def _gen_python_classes(self, args: dict) -> dict:
        err = self._require_domain_model("generate_python_classes")
        if err:
            return err
        from besser.generators.python_classes import PythonGenerator
        out = self._gen_dir("python")
        generator = PythonGenerator(model=self.domain_model, output_dir=out)
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_python_classes", generator)}

    def _gen_qiskit(self, args: dict) -> dict:
        if self.quantum_circuit is None:
            return {
                "error": (
                    "generate_qiskit requires a quantum circuit model but this "
                    "project does not include one. Skip this tool and use "
                    "write_file / run_command instead."
                ),
            }
        from besser.generators.qiskit.qiskit_generator import QiskitGenerator
        out = self._gen_dir("qiskit")
        generator = QiskitGenerator(
            model=self.quantum_circuit, output_dir=out,
            backend_type=args.get("backend_type", "aer_simulator"),
            shots=int(args.get("shots", 1024)),
        )
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_qiskit", generator)}

    def _gen_supabase(self, args: dict) -> dict:
        err = self._require_domain_model("generate_supabase")
        if err:
            return err
        from besser.generators.supabase.supabase_generator import SupabaseGenerator
        out = self._gen_dir("supabase")
        generator = SupabaseGenerator(
            model=self.domain_model, output_dir=out,
            user_root=args.get("user_root", "User"),
        )
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_supabase", generator)}

    def _gen_json_object(self, args: dict) -> dict:
        if self.object_model is None:
            return {
                "error": (
                    "generate_json_object requires an object model (ObjectDiagram) "
                    "but this project does not include one. Skip this tool and use "
                    "write_file instead."
                ),
            }
        from besser.generators.json.json_object_generator import JSONObjectGenerator
        out = self._gen_dir("json_object")
        generator = JSONObjectGenerator(model=self.object_model, output_dir=out)
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_json_object", generator)}

    def _gen_baf(self, args: dict) -> dict:
        if self.agent_model is None:
            return {
                "error": (
                    "generate_baf requires an agent model (AgentDiagram) but this "
                    "project does not include one. Skip this tool and use write_file "
                    "instead."
                ),
            }
        # Pure templated generation (GenerationMode.FULL without a config emits the
        # templated agent code); personalization needs a provider key we don't hold
        # here, so we deliberately skip it. Wrapped so a generator error surfaces as
        # a tool error rather than aborting the run.
        try:
            from besser.generators.agents.baf_generator import BAFGenerator
            out = self._gen_dir("baf")
            generator = BAFGenerator(model=self.agent_model, output_dir=out)
            generator.generate()
        except Exception as exc:
            return {"status": "error", "error": f"BAF generation failed: {exc}"}
        return {"status": "ok", "files": self._track_generated_files(out, "generate_baf", generator)}

    def _gen_bpmn(self, args: dict) -> dict:
        if self.bpmn_model is None:
            return {
                "error": (
                    "generate_bpmn requires a BPMN model (BPMNDiagram) but this "
                    "project does not include one. Skip this tool and use write_file "
                    "instead."
                ),
            }
        from besser.generators.bpmn.bpmn_generator import BPMNGenerator
        out = self._gen_dir("bpmn")
        generator = BPMNGenerator(model=self.bpmn_model, output_dir=out)
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_bpmn", generator)}

    def _gen_pytorch(self, args: dict) -> dict:
        if self.nn_model is None:
            return {
                "error": (
                    "generate_pytorch requires a neural-network model (NNDiagram) "
                    "but this project does not include one. Skip this tool and use "
                    "write_file instead."
                ),
            }
        # torch is an OPTIONAL dependency, not installed in the hosted image —
        # import lazily and degrade to a clear tool error rather than crashing.
        try:
            from besser.generators.nn.pytorch.pytorch_code_generator import (
                PytorchGenerator,
            )
            out = self._gen_dir("pytorch")
            generator = PytorchGenerator(
                model=self.nn_model, output_dir=out,
                generation_type=args.get("generation_type", "subclassing"),
            )
            generator.generate()
        except ImportError as exc:
            return {"status": "error", "error": f"PyTorch is not installed in this environment ({exc})."}
        except Exception as exc:
            return {"status": "error", "error": f"PyTorch generation failed: {exc}"}
        return {"status": "ok", "files": self._track_generated_files(out, "generate_pytorch", generator)}

    def _gen_tensorflow(self, args: dict) -> dict:
        if self.nn_model is None:
            return {
                "error": (
                    "generate_tensorflow requires a neural-network model (NNDiagram) "
                    "but this project does not include one. Skip this tool and use "
                    "write_file instead."
                ),
            }
        # tensorflow is an OPTIONAL dependency — import lazily and degrade cleanly.
        try:
            from besser.generators.nn.tf.tf_code_generator import TFGenerator
            out = self._gen_dir("tensorflow")
            generator = TFGenerator(
                model=self.nn_model, output_dir=out,
                generation_type=args.get("generation_type", "subclassing"),
            )
            generator.generate()
        except ImportError as exc:
            return {"status": "error", "error": f"TensorFlow is not installed in this environment ({exc})."}
        except Exception as exc:
            return {"status": "error", "error": f"TensorFlow generation failed: {exc}"}
        return {"status": "ok", "files": self._track_generated_files(out, "generate_tensorflow", generator)}

    def _gen_java_classes(self, args: dict) -> dict:
        err = self._require_domain_model("generate_java_classes")
        if err:
            return err
        from besser.generators.java_classes import JavaGenerator
        out = self._gen_dir("java")
        generator = JavaGenerator(model=self.domain_model, output_dir=out)
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_java_classes", generator)}

    def _gen_sql(self, args: dict) -> dict:
        err = self._require_domain_model("generate_sql")
        if err:
            return err
        from besser.generators.sql import SQLGenerator
        out = self._gen_dir("sql")
        generator = SQLGenerator(model=self.domain_model, output_dir=out)
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_sql", generator)}

    def _gen_json_schema(self, args: dict) -> dict:
        err = self._require_domain_model("generate_json_schema")
        if err:
            return err
        from besser.generators.json import JSONSchemaGenerator
        out = self._gen_dir("jsonschema")
        generator = JSONSchemaGenerator(
            model=self.domain_model, output_dir=out,
            mode=args.get("mode", "regular"),
        )
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_json_schema", generator)}

    def _gen_rest_api(self, args: dict) -> dict:
        err = self._require_domain_model("generate_rest_api")
        if err:
            return err
        from besser.generators.rest_api import RESTAPIGenerator
        out = self._gen_dir(_APPLICATION_OUTPUT_DIRS["generate_rest_api"])
        generator = RESTAPIGenerator(
            model=self.domain_model, output_dir=out,
            http_methods=args.get("http_methods", ["GET", "POST", "PUT", "DELETE"]),
        )
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_rest_api", generator)}

    def _gen_react(self, args: dict) -> dict:
        err = self._require_domain_model("generate_react")
        if err:
            return err
        if not self.gui_model:
            return {"error": "No GUI model available. The React generator requires a GUI model."}
        from besser.generators.react import ReactGenerator
        out = self._gen_dir("react")
        generator = ReactGenerator(model=self.domain_model, gui_model=self.gui_model, output_dir=out,
                                   app_name=self.app_name)
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_react", generator)}

    def _gen_web_app(self, args: dict) -> dict:
        err = self._require_domain_model("generate_web_app")
        if err:
            return err
        if not self.gui_model:
            return {"error": "No GUI model available. The WebApp generator requires a GUI model."}
        from besser.generators.web_app import WebAppGenerator
        out = self._gen_dir(_APPLICATION_OUTPUT_DIRS["generate_web_app"])
        # An agent no screen uses stays out of the web app, as on /generate-output.
        ships_agent = gui_uses_agent(self.gui_model)
        if self.agent_model is not None and not ships_agent:
            logger.warning("generate_web_app: agent %s left out, no screen uses it", self.agent_model.name)
        generator = WebAppGenerator(
            model=self.domain_model, gui_model=self.gui_model, output_dir=out,
            agent_model=self.agent_model if ships_agent else None,
            agent_config=self.agent_config if ships_agent else None,
            app_name=self.app_name,
        )
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_web_app", generator)}

    def _gen_rdf(self, args: dict) -> dict:
        err = self._require_domain_model("generate_rdf")
        if err:
            return err
        from besser.generators.rdf import RDFGenerator
        out = self._gen_dir("rdf")
        generator = RDFGenerator(model=self.domain_model, output_dir=out)
        generator.generate()
        return {"status": "ok", "files": self._track_generated_files(out, "generate_rdf", generator)}
