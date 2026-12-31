"""What a generator's output keeps of an imported schema, read from the files it wrote.

The SQL generator is observed by reading its schema back (``besser.BUML.notations.db_to_buml.attribution``). The other
generators on the SQL path write code, which is observed here: each runs on the class model into a scratch folder,
and its files are read **as text**. Generated code is never imported or executed.

A file is read once, and a finding is the generator's that **writes** it. The REST API, the backend and the web
application include other generators and write none of those files themselves (``USES``): they are not run, they
are not charged with the files they include, and they say which generators they use. Fixing the generator that
writes a file clears the finding for everything that includes it.

Three features are probed, the ones a generator can carry from an imported schema (``AUTO_INCREMENT``, ``ENUM``,
``CHECK``), and only for the items that reached the class model: an item the importer or the metamodel lost never
got here, so it is the part's ``untested`` and not its loss. A feature the files do not show is a ``generator``
finding (the model holds it, the output does not), with the file and line that was read.

What is read, by file:

* ``sql_alchemy.py``: ``AUTO_INCREMENT`` is a single integer ``primary_key=True`` column without
  ``autoincrement=False`` (SQLAlchemy numbers it itself); ``ENUM`` is ``Enum(...)`` on the column; ``CHECK`` is a
  ``CheckConstraint`` of that name in the table's class.
* ``pydantic_classes.py``: ``AUTO_INCREMENT`` is an ``id`` the schema does not require (a required ``id: int``
  makes the caller number the row); ``ENUM`` is a field typed by an ``Enum`` class; ``CHECK`` is a validator whose
  docstring names the constraint.

The web application's own files (its frontend) and the REST API's routes are not read.
"""
from __future__ import annotations

import importlib
import logging
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from besser.BUML.metamodel.structural import DomainModel, Enumeration
from besser.BUML.notations.db_to_buml.attribution import (
    AUTO_INCREMENT, CHECK, ENUM, IMPORTER, METAMODEL, NOT_HELD, Attribution, Carry, Finding, Observation,
    classify,
)
from besser.BUML.notations.db_to_buml.features import feature_items
from besser.BUML.notations.db_to_buml.mapping import element_id
from besser.BUML.notations.db_to_buml.snapshot import SchemaSnapshot
from besser.generators.registry import get_generator
from besser.utilities.web_modeling_editor.backend.constants.constants import TEMP_DIR_PREFIX

logger = logging.getLogger(__name__)

__all__ = ["PROBED", "PROBE_FILES", "USES", "observe_generators", "probe_files"]

#: The features the files of a code generator are read for.
PROBED = frozenset({AUTO_INCREMENT, ENUM, CHECK})
#: The files read, by the generator that writes them: ``(path suffix, kind)``.
PROBE_FILES: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "sqlalchemy": (("sql_alchemy.py", "orm"),),
    "pydantic": (("pydantic_classes.py", "schema"),),
}
#: The generators a composite generator runs, whose files it includes (``RESTAPIGenerator`` runs the Pydantic one,
#: ``BackendGenerator`` the SQLAlchemy, Pydantic and REST API ones, ``WebAppGenerator`` the backend).
USES: Dict[str, Tuple[str, ...]] = {
    "rest_api": ("pydantic",),
    "backend": ("sqlalchemy", "pydantic", "rest_api"),
    "web_app": ("backend",),
}


@dataclass(frozen=True)
class _Hit:
    """What one file shows of one item: where it was read and whether the feature is there."""
    carried: bool
    where: str  # ``file:line: text``
    shown: str  # the value as the output spells it


@dataclass(frozen=True)
class _Item:
    """An item of the source that reached the model, with what the probes need to find it."""
    feature: str
    object: str  # as in SourceRef.object
    table: str
    name: str  # the column or the constraint
    source_value: str
    model_value: str


def _blocks(text: str) -> Dict[str, Tuple[int, List[str]]]:
    """The class blocks of a file: ``{class name: (first line number, lines)}``."""
    blocks: Dict[str, Tuple[int, List[str]]] = {}
    current: Optional[str] = None
    for number, line in enumerate(text.splitlines(), start=1):
        header = re.match(r"class (\w+)\(", line)
        if header:
            current = header.group(1)
            blocks[current] = (number, [])
        elif current is not None:
            blocks[current][1].append(line)
    return blocks


def _line_of(block: Tuple[int, List[str]], pattern: str) -> Optional[Tuple[int, str]]:
    first, lines = block
    for offset, line in enumerate(lines, start=1):
        if re.match(pattern, line):
            return first + offset, line.strip()
    return None


def _orm_hit(item: _Item, name: str, text: str) -> _Hit:
    block = _blocks(text).get(item.table)
    if block is None:
        return _Hit(False, f"{name}: no class {item.table}", NOT_HELD)
    if item.feature == CHECK:
        found = _line_of(block, rf".*CheckConstraint\(.*{re.escape(item.name)}")
        return (_Hit(True, f"{name}:{found[0]}: {found[1]}", found[1]) if found
                else _Hit(False, f"{name}: class {item.table} holds no CheckConstraint {item.name}", NOT_HELD))
    column = _line_of(block, rf"\s+{re.escape(item.name)}\s*:")
    if column is None:
        return _Hit(False, f"{name}: class {item.table} has no column {item.name}", NOT_HELD)
    number, line = column
    where = f"{name}:{number}: {line}"
    if item.feature == ENUM:
        return _Hit("Enum(" in line, where, line)
    primary = [entry for entry in block[1] if "primary_key=True" in entry]
    auto = "primary_key=True" in line and len(primary) == 1 and "Mapped_[int]" in line and "autoincrement=False" not in line
    return _Hit(auto, where, line)


def _schema_hit(item: _Item, name: str, text: str) -> _Hit:
    blocks = _blocks(text)
    if item.feature == CHECK:
        for number, line in enumerate(text.splitlines(), start=1):
            if f"OCL Constraint: {item.name}" in line:
                return _Hit(True, f"{name}:{number}: {line.strip()}", line.strip())
        return _Hit(False, f"{name}: no validator for {item.name}", NOT_HELD)
    block = blocks.get(item.table) or blocks.get(f"{item.table}Create")
    if block is None:
        return _Hit(False, f"{name}: no class {item.table}", NOT_HELD)
    column = _line_of(block, rf"\s+{re.escape(item.name)}\s*:")
    if column is None:
        return _Hit(False, f"{name}: class {item.table} has no field {item.name}", NOT_HELD)
    number, line = column
    where = f"{name}:{number}: {line}"
    if item.feature == ENUM:
        annotation = re.match(r"\w+\s*:\s*(\w+)", line)  # the line is stripped
        enums = set(re.findall(r"class (\w+)\((?:enum\.)?Enum\)", text))
        return _Hit(bool(annotation) and annotation.group(1) in enums, where, line)
    required = "Optional[" not in line and "=" not in line.split("#")[0]
    return _Hit(not required, where, line)


_READERS: Dict[str, Callable[[_Item, str, str], _Hit]] = {"orm": _orm_hit, "schema": _schema_hit}


def probe_files(items: Sequence[_Item], files: Dict[str, str], kinds: Sequence[Tuple[str, str]]
                ) -> Dict[Tuple[str, str], List[_Hit]]:
    """What each file of ``kinds`` (``(path suffix, kind)``) shows of each item: ``{(feature, object): [hits]}``."""
    hits: Dict[Tuple[str, str], List[_Hit]] = {(item.feature, item.object): [] for item in items}
    for suffix, kind in kinds:
        path = next((path for path in sorted(files) if path.endswith(suffix)), None)
        for item in items:
            reader = _READERS[kind]
            hits[(item.feature, item.object)].append(
                reader(item, suffix, files[path]) if path is not None else _Hit(False, f"{suffix}: not written", NOT_HELD))
    return hits


# --- the items, then the generators --------------------------------------------------------------------------------

def _model_text(model: DomainModel, table: str, column: str, feature: str) -> str:
    prop = next((p for cls in model.get_classes() for p in cls.attributes
                 if p.id == element_id("column", table, column)), None)
    if feature == AUTO_INCREMENT:
        return "id attribute" if prop is not None and prop.is_id else NOT_HELD
    if prop is not None and isinstance(prop.type, Enumeration):
        return f"{prop.type.name}({', '.join(literal.name for literal in prop.type.literals)})"
    return NOT_HELD


def _items(snapshot: SchemaSnapshot, model: DomainModel, attribution: Attribution) -> List[_Item]:
    """The AUTO_INCREMENT, ENUM and CHECK items that reached the class model."""
    lost = {(finding.object, finding.aspect) for finding in attribution.findings
            if finding.owner in (IMPORTER, METAMODEL)}
    columns = {column.source.object: (table.name, column) for table in snapshot.tables for column in table.columns}
    checks = {check.source.object: (table.name, check) for table in snapshot.tables for check in table.checks}
    found: List[_Item] = []
    for feature, objects in feature_items(snapshot).items():
        for obj in objects if feature in PROBED else ():
            if (obj, feature) in lost:
                continue
            if feature == CHECK:
                table, check = checks[obj]
                found.append(_Item(feature, obj, table, check.name or "", check.sqltext, "OCL constraint"))
            else:
                table, column = columns[obj]
                found.append(_Item(feature, obj, table, column.name,
                                   "AUTO_INCREMENT" if feature == AUTO_INCREMENT else column.type,
                                   _model_text(model, table, column.name, feature)))
    return found


def _run(generator_id: str, model: DomainModel, output: Path) -> None:
    spec = get_generator(generator_id)
    module, _, name = spec.class_path.partition(":")
    generator = getattr(importlib.import_module(module), name)
    if generator_id == "sqlalchemy":
        generator(model, output_dir=str(output), dbms="sqlite").generate()
    else:
        generator(model, output_dir=str(output)).generate()


def _read_tree(output: Path) -> Dict[str, str]:
    files: Dict[str, str] = {}
    for path in sorted(output.rglob("*.py")):
        files[path.relative_to(output).as_posix()] = path.read_text(encoding="utf-8")
    return files


def _finding(item: _Item, generator_id: str, lost: List[_Hit]) -> Finding:
    note = {AUTO_INCREMENT: "the output makes the caller number the row.",
            ENUM: "the output types the field as a plain value.",
            CHECK: "the output has no rule for it."}[item.feature]
    verdict = classify(holds=True, can_hold=True, cosmetic=False, note=note)
    return Finding(item.object, item.feature, item.source_value, item.model_value, lost[0].shown, verdict.owner,
                   verdict.reason, generator_id, f"{generator_id} output read as text, {lost[0].where}")


def observe_generators(snapshot: SchemaSnapshot, model: DomainModel, attribution: Attribution,
                       generator_ids: Sequence[str]) -> Attribution:
    """``attribution`` plus what the files of each generator of ``generator_ids`` keep of the schema.

    A generator that includes others (``USES``) is observed as including them. One that has no probe (``sql`` is
    observed already) or that fails to run is left unobserved: its parts are ``untested``, and a failure is logged.
    """
    items = _items(snapshot, model, attribution)
    for generator_id in generator_ids:
        if attribution.observed(generator_id) is not None:
            continue
        if generator_id in USES:
            evidence = f"includes the output of {', '.join(USES[generator_id])}; those files are read under their own id"
            attribution = attribution.with_observation(
                Observation(generator_id, frozenset(), (), evidence, USES[generator_id]), [])
            continue
        kinds = PROBE_FILES.get(generator_id)
        if kinds is None:
            continue
        try:
            with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as scratch:
                _run(generator_id, model, Path(scratch))
                files = _read_tree(Path(scratch))
        except Exception as exc:  # a generator that cannot run on this model is reported, not fatal
            logger.warning("Generator %s could not run on the imported model (%s); its parts are untested.",
                           generator_id, type(exc).__name__)
            continue
        hits = probe_files(items, files, kinds)
        findings: List[Finding] = []
        carries: List[Carry] = []
        for item in items:
            outcome = hits[(item.feature, item.object)]
            lost = [hit for hit in outcome if not hit.carried]
            if lost:
                findings.append(_finding(item, generator_id, lost))
            else:
                carries.append(Carry(item.object, item.feature, generator_id,
                                     f"{generator_id} output read as text, {outcome[0].where}"))
        evidence = f"{generator_id} output read as text ({', '.join(name for name, _ in kinds)})"
        attribution = attribution.with_observation(Observation(generator_id, PROBED, tuple(carries), evidence), findings)
    return attribution
