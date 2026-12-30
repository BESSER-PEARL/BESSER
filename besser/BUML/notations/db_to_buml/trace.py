"""The trace of one recovery: which database item each recovered model element came from.

It is the reverse of a generation trace (``besser.utilities.generation_trace``): one
:class:`ModelExtraction` operation, performed by ``actor_name`` with the ``db_to_buml``
:class:`ModelGenerator`, reads one :class:`CodeArtifact` per database item (the schema, each
table, column, foreign key) and writes one :class:`ModelArtifact` per recovered element (the
model, each class, attribute, enumeration, literal, association and association end). Each
:class:`Provenance` of the mapping is a :class:`TraceLink` from the item to the element, with
the mapping rule as :class:`RuleEvidence` and confidence 1 (the rules are deterministic).

A source artifact's content is a one-line description of the item (``customer_id INTEGER NOT
NULL``): what the editor's trace views show for it. Its ``path`` is the source URI, which holds
no credential.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Dict, List, Optional

from besser.BUML.metamodel.structural import Class, DomainModel, Element, Enumeration
from besser.BUML.metamodel.traceability import (
    CodeArtifact, Confidence, ExecutionStatus, ModelArtifact, ModelExtraction, ModelGenerator, Person,
    RuleEvidence, ToolCall, TraceLink, TraceModel,
)
from besser.BUML.notations.db_to_buml.mapping import Recovery
from besser.BUML.notations.db_to_buml.snapshot import (
    ColumnInfo, ForeignKeyInfo, SchemaSnapshot, SourceRef, TableInfo,
)

__all__ = ["TOOL_NAME", "recovery_trace"]

logger = logging.getLogger(__name__)

TOOL_NAME = "db_to_buml"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _column_text(column: ColumnInfo) -> str:
    parts = [column.name, column.type, "NULL" if column.nullable else "NOT NULL"]
    if column.primary_key:
        parts.append("PRIMARY KEY")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def _fk_text(fk: ForeignKeyInfo) -> str:
    text = (f"FOREIGN KEY ({', '.join(fk.columns)}) REFERENCES {fk.referred_table} "
            f"({', '.join(fk.referred_columns)})")
    for verb, action in (("DELETE", fk.on_delete), ("UPDATE", fk.on_update)):
        if action:
            text += f" ON {verb} {action}"
    return text


# A dump larger than this is not kept in the trace: the project would carry megabytes of INSERT rows.
MAX_SOURCE_TEXT_CHARS = 1_000_000


def statement_end_line(text: str, first_line: int) -> int:
    """The line a statement that starts on ``first_line`` ends on: the first line that ends with ``;``."""
    lines = text.split("\n")
    for number in range(first_line, len(lines) + 1):
        if lines[number - 1].split("--")[0].rstrip().endswith(";"):
            return number
    return first_line


class _Sources:
    """The CodeArtifact of each database item, under its table's, under the schema's.

    ``text`` is the dump the items were read from (None for a live database): the file artifact keeps it, so
    a reader of the trace sees the lines each table was read from.
    """

    def __init__(self, snapshot: SchemaSnapshot, text: Optional[str] = None):
        self.artifacts: List[CodeArtifact] = []
        self.by_ref: Dict[SourceRef, CodeArtifact] = {}
        self.text = text if text is not None and len(text) <= MAX_SOURCE_TEXT_CHARS else None
        if text is not None and self.text is None:
            logger.warning("The dump is %d characters: its text is not kept in the trace, so the source lines are not shown.",
                           len(text))
        root = self.add(snapshot.source, snapshot.schema or snapshot.source.uri,
                        self.text if self.text is not None
                        else f"{snapshot.dialect} schema {snapshot.schema or ''}".strip(), None)
        for table in snapshot.tables:
            self.table(table, root)
        for view in snapshot.views:
            self.add(view, view.object, f"VIEW {view.object}", root)

    def add(self, ref: SourceRef, name: str, content: str, parent: Optional[CodeArtifact],
            end_line: Optional[int] = None) -> CodeArtifact:
        artifact = self.by_ref.get(ref)
        if artifact is None:
            artifact = CodeArtifact(name, ref.uri, _sha256(content), content=content, start_line=ref.line,
                                    end_line=end_line or ref.line, parent=parent)
            self.by_ref[ref] = artifact
            self.artifacts.append(artifact)
        return artifact

    def table(self, table: TableInfo, root: CodeArtifact):
        end = statement_end_line(self.text, table.source.line) if self.text and table.source.line else None
        artifact = self.add(table.source, table.name, f"TABLE {table.name}", root, end)
        for column in table.columns:
            self.add(column.source, f"{table.name}.{column.name}", _column_text(column), artifact)
        for fk in table.foreign_keys:
            self.add(fk.source, fk.source.object, _fk_text(fk), artifact)
        for unique in table.unique_constraints:
            self.add(unique.source, unique.source.object, f"UNIQUE ({', '.join(unique.columns)})", artifact)
        for index in table.indexes:
            self.add(index.source, index.source.object, f"INDEX ({', '.join(index.columns)})", artifact)
        for check in table.checks:
            self.add(check.source, check.source.object, f"CHECK {check.sqltext}", artifact)


def _model_artifacts(model: DomainModel) -> List[ModelArtifact]:
    """A ModelArtifact per element of ``model``: members under their class, enumeration or association."""
    root = ModelArtifact(element=model)
    artifacts = [root]

    def add(element: Element, parent: ModelArtifact) -> ModelArtifact:
        artifact = ModelArtifact(element=element, parent=parent)
        artifacts.append(artifact)
        return artifact

    for model_type in sorted(model.types, key=lambda t: t.id or t.name):
        if isinstance(model_type, Class):
            owner = add(model_type, root)
            for attribute in sorted(model_type.attributes, key=lambda a: a.id or a.name):
                add(attribute, owner)
        elif isinstance(model_type, Enumeration):
            owner = add(model_type, root)
            for literal in sorted(model_type.literals, key=lambda lit: lit.id or lit.name):
                add(literal, owner)
    for constraint in sorted(model.constraints, key=lambda c: c.id or c.name):
        add(constraint, root)
    for association in sorted(model.associations, key=lambda a: a.id or a.name):
        owner = add(association, root)
        for end in sorted(association.ends, key=lambda e: e.id or e.name):
            add(end, owner)
    return artifacts


def recovery_trace(snapshot: SchemaSnapshot, recovery: Recovery, *, actor_name: str, tool_version: str,
                   started_at: datetime, ended_at: datetime, source_text: Optional[str] = None) -> TraceModel:
    """The trace fragment of mapping ``snapshot`` to ``recovery.model`` (``project_id`` None:
    the caller merges it into the project trace). ``source_text`` is the dump the snapshot was read from."""
    sources = _Sources(snapshot, source_text)
    targets = _model_artifacts(recovery.model)
    by_element = {id(artifact.element): artifact for artifact in targets}

    actor = Person(actor_name)
    tool = ModelGenerator(TOOL_NAME, tool_version)
    call = ToolCall(tool, 0, status=ExecutionStatus.SUCCEEDED, started_at=started_at, ended_at=ended_at)
    operation = ModelExtraction([actor], status=ExecutionStatus.SUCCEEDED, started_at=started_at,
                                ended_at=ended_at, tool_calls=[call], reads=list(sources.artifacts),
                                writes=list(targets))
    links = [
        TraceLink(sources.by_ref[item.source], by_element[id(item.element)], operation,
                  [RuleEvidence(item.rule, timestamp=ended_at)], Confidence(1.0, timestamp=ended_at),
                  timestamp=ended_at)
        for item in recovery.provenance
    ]
    return TraceModel(actors=[actor], tools=[tool], artifacts=[*sources.artifacts, *targets],
                      operations=[operation], trace_links=links)
