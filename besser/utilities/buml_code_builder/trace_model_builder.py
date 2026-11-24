"""
Trace Model Builder: Generates Python code for BESSER traceability models.

Counterpart of ``parse_trace_code`` in
``besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json
.trace_converter``, which loads the code this module writes through
``safe_load_buml``. The emitted code therefore sticks to literals and
constructor calls on the public names of ``besser.BUML.metamodel.traceability``,
imported under ``TRACE_IMPORT_NAMES`` (``Person as TracePerson``) so that a model
class called ``Person`` cannot shadow them.

Every trace element keeps its id and timestamp. A file's content is not written (its hash,
path and line range are): the code would double the file the trace is about, and a project
file has to stay under the import cap. The JSON export of a project keeps it. Variables are numbered
(``artifact_3``, ``change_12``) rather than named after elements: trace names
are free text, and a trace can hold many elements with the same name.

In a project file the trace follows its models, so a model element it is about is
referenced, not repeated: ``TraceModelArtifact(element=Library)``. The variable is the
one the structural section binds the element to, found with the structural
builder's own public naming helpers (:func:`structural_variables`), or, for an
association, reported by the builder as it writes it. An element without such a
variable (a literal, a deleted element) stays a record with its name, type and id;
the importer matches it by name.
"""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TextIO

from besser.BUML.metamodel.structural import AssociationClass, DomainModel
from besser.BUML.metamodel.traceability import (
    LLM,
    Agent,
    AIEvidence,
    Artifact,
    ChangeEvent,
    CodeArtifact,
    CodeGeneration,
    Confidence,
    Conversation,
    Evidence,
    LogRecord,
    ModelArtifact,
    ModelingSession,
    Operation,
    PromptArtifact,
    RequirementArtifact,
    RequirementExtraction,
    RuleEvidence,
    ToolCall,
    TraceElement,
    TraceLink,
    TraceModel,
)
from besser.utilities.buml_code_builder.common import (
    TRACE_IMPORT_NAMES,
    _comment_safe,
    _escape_python_string,
    attribute_var_name,
    buml_header,
    method_var_name,
    safe_class_name,
    section_banner,
)

__all__ = ["trace_model_to_code", "structural_variables", "TRACE_SECTION_KEYWORD"]

#: The trace section's own variables (and names it reads): an element variable with one of
#: these names would be shadowed before the trace references it, so it is not referenced.
_TRACE_NAMES = re.compile(r"^((actor|tool|artifact|change|log|call|operation|evidence|confidence|link)_\d+|datetime)$")

#: Section keyword of a trace in a project file; ``project_to_json`` splits on it.
TRACE_SECTION_KEYWORD = "TRACEABILITY"

#: The metaclasses are imported under ``TRACE_IMPORT_NAMES`` (``Person as TracePerson``), so a
#: model class called ``Person`` neither hides them nor is replaced by one when the file runs.
_IMPORTS = "".join(f"    {name if alias == name else f'{name} as {alias}'},\n"
                   for name, alias in TRACE_IMPORT_NAMES.items())
_T = TRACE_IMPORT_NAMES


def trace_model_to_code(model: TraceModel, file_path: str, model_var_name: str = "trace_model",
                        references: dict[str, str] | None = None):
    """
    Generates Python code for a TraceModel.

    Args:
        model (TraceModel): The trace.
        file_path (str): The path to save the generated code.
        model_var_name (str, optional): Name of the TraceModel variable in the
            generated code. ``project_to_json`` reads a project's trace from the
            ``trace_model`` variable, so ``project_to_code`` keeps the default.
        references (dict, optional): The variables of the model elements the code
            can reference, from :func:`structural_variables`. Without it every
            model artifact is written as a record.
    """
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(buml_header())
        f.write(section_banner(TRACE_SECTION_KEYWORD) + "\n")
        f.write("import datetime\n")
        f.write(f"from besser.BUML.metamodel.traceability import (\n{_IMPORTS})\n\n")
        _TraceWriter(f, references or {}).write(model, model_var_name)


def model_key(name: str) -> str:
    """The :func:`structural_variables` key of a whole model, which carries no id of its own."""
    return f"model:{name}"


def structural_variables(domain_models: Sequence[tuple[DomainModel, str]],
                         other_models: Iterable[DomainModel] = (),
                         association_variables: dict[str, str] | None = None,
                         other_association_variables: Iterable[str] = ()) -> dict[str, str]:
    """The variables a project file binds model elements to, for the trace to reference.

    Keyed by element id (classes, enumerations, association classes, their attributes and
    methods) and by :func:`model_key` (the models themselves). The names come from the
    structural builder's public helpers, so they are the ones its sections define. A name
    that two elements would share in the one file (two diagrams with a class ``Book``), or
    that the trace section uses itself, is left out: those elements stay records.

    Args:
        domain_models: Each written domain model with its variable (``domain_model``, ...).
        other_models: Domain models written in the same file whose names can collide
            (the user reference model), not referenced themselves.
        association_variables: The variable of each association of ``domain_models``, by id, as
            ``domain_model_to_code`` reported it. Referenced, so two associations of the same name
            (written ``books`` and ``books_1``) are told apart.
        other_association_variables: The association variables of ``other_models``, which can collide.
    """
    candidates: list[tuple[str | None, str]] = []  # (key or None when not referenced, variable)

    def collect(model: DomainModel, key: bool):
        for type_ in model.types:
            if not hasattr(type_, "attributes") and not hasattr(type_, "literals"):
                continue  # primitive types are not written as variables
            candidates.append((type_.id if key else None, safe_class_name(type_.name)))
            for attribute in getattr(type_, "attributes", ()):
                candidates.append((attribute.id if key else None, attribute_var_name(type_.name, attribute.name)))
            if not isinstance(type_, AssociationClass):
                for method in getattr(type_, "methods", ()):
                    candidates.append((method.id if key else None, method_var_name(type_.name, method.name)))

    for model, variable in domain_models:
        candidates.append((model_key(model.name), variable))
        collect(model, key=True)
    for model in other_models:
        collect(model, key=False)
    candidates.extend((association_variables or {}).items())
    candidates.extend((None, variable) for variable in other_association_variables)

    uses = Counter(variable for _, variable in candidates)
    keys = Counter(key for key, _ in candidates if key)
    return {key: variable for key, variable in candidates
            if key and uses[variable] == 1 and keys[key] == 1 and not _TRACE_NAMES.match(variable)}


def _string(value: str) -> str:
    return f'"{_escape_python_string(value)}"'


def _optional(value) -> str:
    """A string or int literal, or None."""
    if value is None:
        return "None"
    return _string(value) if isinstance(value, str) else repr(value)


def _common(element: TraceElement) -> str:
    """The ``id=`` and ``timestamp=`` arguments every trace element is rebuilt with."""
    iso = element.timestamp.isoformat()
    return f"id={_string(element.id)}, timestamp=datetime.datetime.fromisoformat({_string(iso)})"


def _var_list(variables: list[str]) -> str:
    return "[" + ", ".join(variables) + "]"


class _TraceWriter:
    """Writes one trace, keeping the variable bound to each element id."""

    def __init__(self, out: TextIO, references: dict[str, str]):
        self.out = out
        self.references = references
        self.vars: dict[str, str] = {}
        self.counts: Counter = Counter()

    def _bind(self, element: TraceElement, prefix: str, constructor: str):
        self.counts[prefix] += 1
        var = f"{prefix}_{self.counts[prefix]}"
        self.vars[element.id] = var
        self.out.write(f"{var} = {constructor}\n")

    def _refs(self, elements) -> str:
        return _var_list([self.vars[e.id] for e in elements])

    def write(self, model: TraceModel, model_var_name: str):
        self.out.write("# Actors\n")
        for actor in model.actors:
            version = f", version={_optional(actor.version)}" if isinstance(actor, Agent) else ""
            self._bind(actor, "actor", f"{_T[type(actor).__name__]}({_string(actor.name)}{version}, {_common(actor)})")

        self.out.write("\n# Tools\n")
        for tool in model.tools:
            provider = f", provider={_string(tool.provider)}" if isinstance(tool, LLM) else ""
            self._bind(tool, "tool", f"{_T[type(tool).__name__]}({_string(tool.name)}{provider}, "
                                     f"version={_optional(tool.version)}, {_common(tool)})")

        self.out.write("\n# Artifacts\n")
        for artifact in _parents_first(model.artifacts):
            self._bind(artifact, "artifact", self._artifact(artifact))

        for index, operation in enumerate(model.operations, start=1):
            self._operation(index, operation)

        self.out.write("\n# Trace links\n")
        for link in model.trace_links:
            self._trace_link(link)

        self.out.write(f"\n{model_var_name} = {_T['TraceModel']}(\n")
        self.out.write(f"    project_id={_optional(model.project_id)},\n")
        self.out.write(f"    actors={self._refs(model.actors)},\n")
        self.out.write(f"    tools={self._refs(model.tools)},\n")
        self.out.write(f"    artifacts={self._refs(model.artifacts)},\n")
        self.out.write(f"    operations={self._refs(model.operations)},\n")
        self.out.write(f"    trace_links={self._refs(model.trace_links)},\n")
        self.out.write(")\n")

    def _reference(self, artifact: ModelArtifact) -> str | None:
        """The variable of the element the artifact stands for, when the file defines one."""
        if artifact.element_type == "DomainModel" and artifact.parent is None:
            return self.references.get(model_key(artifact.name))
        return self.references.get(artifact.element_id)

    def _artifact(self, artifact: Artifact) -> str:
        parent = f", parent={self.vars[artifact.parent.id]}" if artifact.parent is not None else ""
        if isinstance(artifact, ModelArtifact):
            element = self._reference(artifact)
            if element:
                return f"{_T['ModelArtifact']}(element={element}{parent}, {_common(artifact)})"
            return (f"{_T['ModelArtifact']}({_string(artifact.name)}, element_id={_string(artifact.element_id)}, "
                    f"element_type={_string(artifact.element_type)}{parent}, {_common(artifact)})")
        if isinstance(artifact, CodeArtifact):
            revision_of = (f", revision_of={self.vars[artifact.revision_of.id]}"
                           if artifact.revision_of is not None else "")
            # No content: the B-UML export keeps a file's hash, path and lines, not the file
            # (the JSON export keeps it), so a project with its trace stays importable.
            return (f"{_T['CodeArtifact']}({_string(artifact.name)}, path={_string(artifact.path)}, "
                    f"content_hash={_string(artifact.content_hash)}, "
                    f"start_line={_optional(artifact.start_line)}, end_line={_optional(artifact.end_line)}"
                    f"{parent}{revision_of}, {_common(artifact)})")
        if isinstance(artifact, PromptArtifact):
            return (f"{_T['PromptArtifact']}({_string(artifact.name)}, content={_string(artifact.content)}, "
                    f"content_hash={_string(artifact.content_hash)}{parent}, {_common(artifact)})")
        if isinstance(artifact, RequirementArtifact):
            return (f"{_T['RequirementArtifact']}({_string(artifact.name)}, quote={_string(artifact.quote)}, "
                    f"kind={_T['RequirementKind']}.{artifact.kind.name}{parent}, {_common(artifact)})")
        raise TypeError(f"Unsupported artifact type {type(artifact).__name__}.")

    def _operation(self, index: int, operation: Operation):
        kind = type(operation).__name__
        actors = ", ".join(_comment_safe(a.name) for a in operation.performed_by)
        self.out.write(f"\n# Operation {index}: {kind} by {actors}\n")
        if not isinstance(operation, (ModelingSession, CodeGeneration, RequirementExtraction, Conversation)):
            raise TypeError(f"Unsupported operation type {kind}.")
        specific = ""
        if isinstance(operation, ModelingSession):
            for change in operation.changes:
                self._bind(change, "change", self._change(change))
            specific = f"changes={self._refs(operation.changes)}, "
        for call in operation.tool_calls:
            for log in call.logs:
                self._bind(log, "log", self._log(log))
            self._bind(call, "call", self._tool_call(call))
        confidence = "None"
        if operation.confidence is not None:
            self._bind(operation.confidence, "confidence", self._confidence(operation.confidence))
            confidence = self.vars[operation.confidence.id]
        self._bind(operation, "operation", (
            f"{_T[kind]}({self._refs(operation.performed_by)}, {specific}"
            f"status={_T['ExecutionStatus']}.{operation.status.name}, "
            f"started_at={self._datetime(operation.started_at)}, ended_at={self._datetime(operation.ended_at)}, "
            f"tool_calls={self._refs(operation.tool_calls)}, "
            f"reads={self._refs(operation.reads)}, writes={self._refs(operation.writes)}, "
            f"confidence={confidence}, id={_string(operation.id)})"
        ))

    @staticmethod
    def _datetime(value) -> str:
        return "None" if value is None else f"datetime.datetime.fromisoformat({_string(value.isoformat())})"

    def _change(self, change: ChangeEvent) -> str:
        return (f"{_T['ChangeEvent']}({_T['ChangeKind']}.{change.kind.name}, {self.vars[change.artifact.id]}, "
                f"feature={_optional(change.feature)}, old_value={_optional(change.old_value)}, "
                f"new_value={_optional(change.new_value)}, {_common(change)})")

    def _tool_call(self, call: ToolCall) -> str:
        tokens = "".join(f", {name}={value}" for name, value in
                         (("input_tokens", call.input_tokens), ("output_tokens", call.output_tokens)) if value is not None)
        return (f"{_T['ToolCall']}({self.vars[call.tool.id]}, {call.sequence_number}, "
                f"status={_T['ExecutionStatus']}.{call.status.name}, started_at={self._datetime(call.started_at)}, "
                f"ended_at={self._datetime(call.ended_at)}, logs={self._refs(call.logs)}{tokens}, id={_string(call.id)})")

    @staticmethod
    def _log(log: LogRecord) -> str:
        return (f"{_T['LogRecord']}({_string(log.content)}, {log.sequence_number}, "
                f"{_T['LogType']}.{log.log_type.name}, {_common(log)})")

    def _evidence(self, evidence: Evidence) -> str:
        logs = f", logs={self._refs(evidence.logs)}" if evidence.logs else ""
        if isinstance(evidence, RuleEvidence):
            return f"{_T['RuleEvidence']}({_string(evidence.rule)}{logs}, {_common(evidence)})"
        if isinstance(evidence, AIEvidence):
            return f"{_T['AIEvidence']}({_string(evidence.algorithm)}{logs}, {_common(evidence)})"
        raise TypeError(f"Unsupported evidence type {type(evidence).__name__}.")

    def _trace_link(self, link: TraceLink):
        for evidence in link.evidence:
            self._bind(evidence, "evidence", self._evidence(evidence))
        confidence = "None"
        if link.confidence is not None:
            self._bind(link.confidence, "confidence", self._confidence(link.confidence))
            confidence = self.vars[link.confidence.id]
        self._bind(link, "link", (
            f"{_T['TraceLink']}({self.vars[link.source.id]}, {self.vars[link.target.id]}, {self.vars[link.operation.id]}, "
            f"evidence={self._refs(link.evidence)}, confidence={confidence}, {_common(link)})"
        ))

    def _confidence(self, confidence: Confidence) -> str:
        return (f"{_T['Confidence']}({confidence.value!r}, "
                f"explanation={_optional(confidence.explanation)}, {_common(confidence)})")


def _parents_first(artifacts: list[Artifact]) -> list[Artifact]:
    """``artifacts`` reordered so that each comes after its parent and the version it revises,
    which its constructor call references. Iterative: a chain can be thousands long."""
    ordered: list[Artifact] = []
    placed = set()

    def before(artifact: Artifact) -> list[Artifact]:
        earlier = [artifact.parent]
        if isinstance(artifact, CodeArtifact):
            earlier.append(artifact.revision_of)
        return [a for a in earlier if a is not None and a.id not in placed]

    for artifact in artifacts:
        stack = [artifact]
        while stack:
            top = stack[-1]
            if top.id in placed:
                stack.pop()
                continue
            waiting = before(top)
            if waiting:
                stack.extend(reversed(waiting))  # the parent first, as written before
                continue
            placed.add(top.id)
            ordered.append(stack.pop())
    return ordered
