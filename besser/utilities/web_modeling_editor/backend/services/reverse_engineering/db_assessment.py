"""What each part of the pipeline carries of an imported schema, proved by a round trip.

The SQL generator's output is read back as a schema, the code generators' files are read as text and never run
(:mod:`.generator_probes`), and each difference is attributed to the part that lost it
(``besser.BUML.notations.db_to_buml.attribution``). The editor's component diagrams are built from the result.
"""

import logging
import tempfile
import uuid
from pathlib import Path

from besser.BUML.metamodel.structural import DomainModel
from besser.BUML.notations.db_to_buml import RecoveryResult
from besser.BUML.notations.db_to_buml.attribution import attribute
from besser.BUML.notations.db_to_buml.extractors.ddl import read_ddl
from besser.BUML.notations.db_to_buml.features import Assessment, EditorEvidence, assess
from besser.BUML.notations.db_to_buml.snapshot import SchemaSnapshot
from besser.generators.sql import SQLGenerator
from besser.utilities.web_modeling_editor.backend.constants.constants import TEMP_DIR_PREFIX
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.generator_probes import observe_generators

__all__ = ["EDITOR_CARRIES", "EDITOR_EVIDENCE", "SQL_PATH", "assess_import", "regenerated_schema"]

logger = logging.getLogger(__name__)

# The generators an imported schema reaches: each is assessed on its own. Every other generator that reads a class
# diagram is not assessed.
SQL_PATH = ("sql", "sqlalchemy", "pydantic", "rest_api", "backend", "web_app")

# The schema features the editor's JSON converters carry end to end (``class_buml_to_json`` then
# ``process_class_diagram``): an ``is_id`` attribute (AUTO_INCREMENT), an enumeration and its literals (ENUM) and an
# OCL constraint (CHECK). ``test_db_import.py`` runs both sample schemas through them and pins this set. UNSIGNED,
# views, triggers and procedures never reach the editor: the class model does not hold them.
EDITOR_CARRIES = frozenset({"AUTO_INCREMENT", "ENUM", "CHECK"})
EDITOR_EVIDENCE = EditorEvidence(
    EDITOR_CARRIES, "test_db_import.py::test_the_editor_flow_carries_what_it_is_declared_to_carry: "
                    "class_buml_to_json then process_class_diagram kept id, enum and OCL constraint")


def regenerated_schema(model: DomainModel) -> SchemaSnapshot:
    """The SQLite schema the SQL generator writes for ``model``, read back (the target of the round trip)."""
    with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as scratch:
        SQLGenerator(model, scratch, sql_dialect="sqlite").generate()
        text = next(Path(scratch).glob("*.sql")).read_text(encoding="utf-8")
    return read_ddl(text, dialect="sqlite", name="generated.sql")


def assess_import(result: RecoveryResult) -> Assessment:
    """What each part of the pipeline carries of this schema. A round trip that cannot run is an error: a status
    nobody observed would be a guess."""
    try:
        attribution = attribute(result.snapshot, result.model, result.deviations, regenerated_schema(result.model))
        attribution = observe_generators(result.snapshot, result.model, attribution, SQL_PATH)
    except Exception as exc:
        logger.warning("Import assessment: the round trip could not run (%s)", type(exc).__name__)
        raise ConversionError("The round trip of the imported schema could not run, so the pipeline has no statuses.") from exc
    return assess(result.snapshot, attribution, SQL_PATH, result.trace, EDITOR_EVIDENCE)
