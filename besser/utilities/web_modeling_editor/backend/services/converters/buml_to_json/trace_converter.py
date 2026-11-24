"""
TraceModel -> trace file JSON (the ``trace`` of a project export).

The frontend type of this shape is ``TraceFile`` in the webapp's
``shared/types/traceability.ts``; ``json_to_buml/trace_processor.py`` reads it
back. ``parse_trace_code`` loads the Python form of a trace (written by
``buml_code_builder/trace_model_builder.py``, the trace section of a project
export). Element references are ids, timestamps are ISO 8601 UTC with a ``Z``
suffix (what the browser's ``Date.toISOString()`` writes), and optional fields
are left out when unset.
"""

from datetime import datetime
from typing import Any

import besser.BUML.metamodel.traceability.traceability as traceability_module
from besser.BUML.metamodel.traceability import (
    AIEvidence,
    Artifact,
    ChangeEvent,
    CodeArtifact,
    Confidence,
    Evidence,
    LogRecord,
    ModelArtifact,
    ModelingSession,
    Operation,
    PromptArtifact,
    RequirementArtifact,
    RuleEvidence,
    ToolCall,
    TraceLink,
    TraceModel,
)
from besser.utilities.buml_code_builder.common import TRACE_IMPORT_NAMES
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    MAX_BUML_SIZE,
    TRACE_SCHEMA_VERSION,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._safe_buml_loader import (
    SAFE_DATETIME_MODULE,
    safe_load_buml,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    structural_allowed_names,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)

# A trace section (with the structural code it references) is part of a project file, so
# its caps are those of the whole file: the import's MAX_BUML_SIZE, and the AST nodes trace
# code of that size holds (about one per 9 characters; 8 leaves room). The loader's own
# caps (1 MB, 20k nodes) would refuse a trace after a few generations.
_TRACE_MAX_CONTENT_CHARS = MAX_BUML_SIZE
_TRACE_MAX_AST_NODES = MAX_BUML_SIZE // 8


def utc_iso(value: datetime) -> str:
    """A naive-UTC datetime (how trace elements store time) as ISO 8601 with a ``Z`` suffix."""
    return value.isoformat(timespec="milliseconds") + "Z"


def _with_optional(target: dict[str, Any], **fields: Any | None) -> dict[str, Any]:
    """``target`` plus every field whose value is not None."""
    target.update({key: value for key, value in fields.items() if value is not None})
    return target


def _artifact(artifact: Artifact) -> dict[str, Any]:
    data = {"id": artifact.id, "type": type(artifact).__name__, "name": artifact.name,
            "timestamp": utc_iso(artifact.timestamp)}
    if artifact.parent is not None:
        data["parentId"] = artifact.parent.id
    if isinstance(artifact, ModelArtifact):
        if artifact.element_id is None:
            # A reference to an element without an id (a project's Python export run as a script):
            # JSON names elements by id, so the importer assigns them first (project_trace_to_json).
            raise ConversionError(f"ModelArtifact {artifact.id!r} references {artifact.name!r}, which has no id.")
        data.update(elementId=artifact.element_id, elementType=artifact.element_type)
    elif isinstance(artifact, CodeArtifact):
        data.update(path=artifact.path, contentHash=artifact.content_hash)
        _with_optional(data, content=artifact.content, startLine=artifact.start_line, endLine=artifact.end_line,
                       revisionOfId=artifact.revision_of.id if artifact.revision_of is not None else None)
    elif isinstance(artifact, PromptArtifact):
        data.update(content=artifact.content, contentHash=artifact.content_hash)
    elif isinstance(artifact, RequirementArtifact):
        data.update(quote=artifact.quote, kind=artifact.kind.value)
    return data


def _change(change: ChangeEvent) -> dict[str, Any]:
    return _with_optional(
        {"id": change.id, "kind": change.kind.value, "artifactId": change.artifact.id,
         "timestamp": utc_iso(change.timestamp)},
        feature=change.feature, oldValue=change.old_value, newValue=change.new_value,
    )


def _log(log: LogRecord) -> dict[str, Any]:
    return {"id": log.id, "content": log.content, "sequenceNumber": log.sequence_number,
            "logType": log.log_type.value, "timestamp": utc_iso(log.timestamp)}


def _tool_call(call: ToolCall) -> dict[str, Any]:
    return _with_optional(
        {"id": call.id, "toolId": call.tool.id, "sequenceNumber": call.sequence_number,
         "status": call.status.value, "startedAt": utc_iso(call.started_at),
         "logs": [_log(log) for log in call.logs]},
        endedAt=utc_iso(call.ended_at) if call.ended_at else None,
        inputTokens=call.input_tokens, outputTokens=call.output_tokens,
    )


def _operation(operation: Operation) -> dict[str, Any]:
    data = _with_optional(
        {
            "id": operation.id,
            "type": type(operation).__name__,
            "status": operation.status.value,
            "startedAt": utc_iso(operation.started_at),
            "performedBy": [a.id for a in operation.performed_by],
            "toolCalls": [_tool_call(call) for call in operation.tool_calls],
            "reads": [a.id for a in operation.reads],
            "writes": [a.id for a in operation.writes],
        },
        endedAt=utc_iso(operation.ended_at) if operation.ended_at else None,
        confidence=_confidence(operation.confidence) if operation.confidence else None,
    )
    if isinstance(operation, ModelingSession):
        data["changes"] = [_change(c) for c in operation.changes]
    return data


def _evidence(evidence: Evidence) -> dict[str, Any]:
    data = {"id": evidence.id, "type": type(evidence).__name__, "timestamp": utc_iso(evidence.timestamp)}
    if isinstance(evidence, RuleEvidence):
        data["rule"] = evidence.rule
    elif isinstance(evidence, AIEvidence):
        data["algorithm"] = evidence.algorithm
    if evidence.logs:  # left out when there are none, as optional fields are
        data["logIds"] = [log.id for log in evidence.logs]
    return data


def _confidence(confidence: Confidence) -> dict[str, Any]:
    return _with_optional(
        {"id": confidence.id, "value": confidence.value,
         "timestamp": utc_iso(confidence.timestamp)},
        explanation=confidence.explanation,
    )


def _trace_link(link: TraceLink) -> dict[str, Any]:
    return _with_optional(
        {"id": link.id, "sourceId": link.source.id, "targetId": link.target.id, "operationId": link.operation.id,
         "evidence": [_evidence(e) for e in link.evidence], "timestamp": utc_iso(link.timestamp)},
        confidence=_confidence(link.confidence) if link.confidence else None,
    )


def trace_buml_to_json(trace: TraceModel) -> dict[str, Any]:
    """Serialize a TraceModel to the trace file JSON."""
    return {
        "schemaVersion": TRACE_SCHEMA_VERSION,
        "projectId": trace.project_id,
        "actors": [
            _with_optional({"id": a.id, "type": type(a).__name__, "name": a.name, "timestamp": utc_iso(a.timestamp)},
                           version=getattr(a, "version", None))
            for a in trace.actors
        ],
        "tools": [
            _with_optional({"id": t.id, "type": type(t).__name__, "name": t.name, "timestamp": utc_iso(t.timestamp)},
                           version=t.version, provider=getattr(t, "provider", None))
            for t in trace.tools
        ],
        "artifacts": [_artifact(a) for a in trace.artifacts],
        "operations": [_operation(op) for op in trace.operations],
        "traceLinks": [_trace_link(link) for link in trace.trace_links],
    }


def parse_trace_code(content: str, context_code: str | None = None) -> TraceModel:
    """Load the TraceModel that trace B-UML code (``trace_model_builder``) builds.

    ``content`` comes from a user upload, so it runs through ``safe_load_buml``:
    only the public names of ``besser.BUML.metamodel.traceability`` and
    ``datetime.datetime`` can be called, plus the structural ones when
    ``context_code`` is given. The metaclasses are called by the names the trace
    builder imports them under (``TracePerson``), which no model variable takes; by
    their own names (``Person``, as written before) unless a model variable has it.

    Args:
        content: The trace code.
        context_code: The structural code the trace references (``TraceModelArtifact(element=Library)``),
            run first; a project file's STRUCTURAL sections.

    Raises:
        ConversionError: If the code is refused, fails, or builds no TraceModel.
    """
    allowed_names: dict[str, Any] = structural_allowed_names() if context_code else {}
    allowed_names["datetime"] = SAFE_DATETIME_MODULE
    metaclasses = {name: getattr(traceability_module, name) for name in traceability_module.__all__}
    allowed_names.update({alias: metaclasses[name] for name, alias in TRACE_IMPORT_NAMES.items()})
    code = f"{context_code}\n{content}" if context_code else content
    try:
        local_vars = safe_load_buml(code, allowed_names, max_ast_nodes=_TRACE_MAX_AST_NODES,
                                    max_content_chars=_TRACE_MAX_CONTENT_CHARS, shadowable_names=metaclasses)
    except Exception as exc:
        raise ConversionError(f"Failed to load the traceability section: {exc}") from exc
    traces = [value for value in local_vars.values() if isinstance(value, TraceModel)]
    if len(traces) != 1:
        raise ConversionError(f"The traceability section must build one TraceModel, found {len(traces)}.")
    return traces[0]
