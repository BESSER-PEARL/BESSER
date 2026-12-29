__all__ = ["csv_to_domain_model"]

import csv
import io
import logging
import os
import re
from besser.BUML.metamodel.structural.structural import (
    DomainModel, Class, Property, StringType, IntegerType,
    FloatType, BooleanType, BinaryAssociation, Multiplicity,
    UNLIMITED_MAX_MULTIPLICITY
)
from besser.utilities.identifiers import sanitize_identifier

logger = logging.getLogger(__name__)

def infer_type(values):
    """Infer the BUML type from a list of values."""
    is_int = True
    is_float = True
    is_bool = True
    for v in values:
        if v == '' or v is None:
            continue
        try:
            int(v)
        except ValueError:
            is_int = False
        try:
            float(v)
        except ValueError:
            is_float = False
        if str(v).lower() not in {'true', 'false', '0', '1'}:
            is_bool = False
    if is_int:
        return IntegerType
    if is_float:
        return FloatType
    if is_bool:
        return BooleanType
    return StringType

def normalize_name(name: str) -> str:
    name = name.replace('-', '_').replace(' ', '_')
    name = re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()
    if name.endswith('s') and not name.endswith('ss'):
        name = name[:-1]
    return name

def to_camel_case(s: str) -> str:
    parts = re.split(r'[_\-\s]+', s)
    return parts[0].lower() + ''.join(word.capitalize() for word in parts[1:])

def pluralize(s: str) -> str:
    if s.endswith('s'):
        return s
    return s + 's'

def _identifier(text: str, fallback: str, taken) -> str:
    """``text`` as a B-UML name that is not in ``taken``; a valid identifier is kept as it is."""
    name = text if text.isidentifier() else sanitize_identifier(
        text, collapse_underscores=True, strip_underscores=True, empty=fallback)
    candidate, counter = name, 2
    while candidate in taken:
        candidate = f"{name}_{counter}"
        counter += 1
    return candidate

def _is_key(column: str) -> bool:
    return column.lower() == "id" or column.lower().endswith("_id")

def _read_table(source) -> dict:
    """The columns of a CSV file (a path or an open text file) and their types, ``{}`` for an empty file.

    Without data rows nothing says the types: keys are read as numbers, the other columns as text.

    Reads what Excel writes: an optional byte order mark, and ``;`` with decimal commas in most
    European locales. Columns with a blank header, and cells beyond the header, are ignored.
    """
    if isinstance(source, str):
        with open(source, newline='', encoding='utf-8') as f:
            text = f.read()
    else:
        text = "".join(source)
    text = text.removeprefix("\ufeff")

    def rows(delimiter):
        return (row for row in csv.reader(io.StringIO(text, newline=''), delimiter=delimiter) if row)

    delimiter = max((',', ';'), key=lambda d: len(next(rows(d), [])))
    header, *records = [*rows(delimiter)] or [[]]
    types = {}
    for index, title in enumerate(header):
        if not title.strip():
            continue
        values = [row[index] if index < len(row) else None for row in records]
        if delimiter == ';':
            values = [value and value.replace(',', '.') for value in values]
        name = _identifier(title.strip(), "column", types)
        types[name] = infer_type(values) if records or _is_key(name) else StringType
    if not records:
        logger.warning("%s", f"{_file_name(source)} has no data rows: the types of its columns are not known, keys "
                             "were read as numbers and the others as text" if types else
                             f"{_file_name(source)} is empty, no class was made of it")
    return types

def _file_name(source) -> str:
    return os.path.basename(source if isinstance(source, str) else getattr(source, 'name', 'CSVTable'))

def csv_to_domain_model(csv_paths, model_name=None) -> DomainModel:
    """
    Reverse engineer one or more CSV files into a BUML DomainModel with classes and associations.
    Headers and file names that are not identifiers are turned into one (``first name`` -> ``first_name``).
    Args:
        csv_paths: List of CSV file paths or file-like objects.
        model_name: Optional name for the DomainModel.
    Returns:
        DomainModel instance.
    """
    class_map = {}  # class_name -> Class
    field_types = {}  # class_name -> {field: type}
    field_props = {}  # class_name -> {field: Property}
    id_fields = {}  # class_name -> id field name
    fk_candidates = {}  # class_name -> set of fields that are foreign keys
    # 1. First pass: read the files and collect id fields for all classes
    for csv_path in dict.fromkeys(csv_paths):
        types = _read_table(csv_path)
        if not types:
            continue
        class_name = _identifier(os.path.splitext(_file_name(csv_path))[0].strip(), "Table", field_types)
        field_types[class_name] = types
        first_field = next(iter(types))
        id_field = first_field if _is_key(first_field) else None
        if id_field:
            id_fields[class_name] = id_field
        fk_candidates[class_name] = {field for field in types if (field.endswith('_id') or field.lower().endswith('id')) and field != id_field}

    # 2. Second pass: create classes and properties, but always create Property for all fields (add as attribute only if not a true association)
    for class_name, types in field_types.items():
        buml_class = Class(class_name)
        class_map[class_name] = buml_class
        field_props[class_name] = {}
        for field, field_type in types.items():
            prop = Property(name=field, type=field_type, owner=buml_class, is_id=field == id_fields.get(class_name))
            field_props[class_name][field] = prop
            # Only add as attribute if not a true association (foreign key to another class)
            if not (
                field in fk_candidates[class_name]
                and any(
                    normalize_name(target_class)
                    == normalize_name(field[:-3] if field.lower().endswith('_id') else field[:-2] if field.lower().endswith('id') else field)
                    for target_class in id_fields
                )
            ):
                buml_class.add_attribute(prop)

    # 3. Detect foreign keys and create BinaryAssociations
    associations = set()
    for class_name, buml_class in class_map.items():
        for field, prop in field_props[class_name].items():
            if field in fk_candidates[class_name]:
                ref_raw = field[:-3] if field.lower().endswith('_id') else field[:-2] if field.lower().endswith('id') else field
                ref_name = normalize_name(ref_raw)
                for target_class in id_fields:
                    if normalize_name(target_class) == ref_name:
                        target_cls = class_map[target_class]
                        fk_role = to_camel_case(target_class)
                        ref_role = pluralize(class_name.lower())
                        end_fk = Property(name=fk_role, type=target_cls, owner=None, multiplicity=Multiplicity(0, 1))
                        end_target = Property(name=ref_role, type=buml_class, owner=None, multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY))
                        assoc_name = f"{class_name}_{field}_to_{target_class}"
                        assoc = BinaryAssociation(assoc_name, ends={end_fk, end_target})
                        associations.add(assoc)
                        break
    model = DomainModel(model_name or "CSVModel", types=set(class_map.values()), associations=associations)
    return model
