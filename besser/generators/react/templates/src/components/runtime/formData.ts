// What a form reads from its controls, and what an update of a record needs besides that.

export interface FormBlockField {
  // Name of the control in the form, the attribute (or related record) it sets, its type and its label
  name: string;
  field: string;
  type?: string;
  label?: string;
  // Several values: sent as a list, or as one text ("a, b")
  multiple?: "list" | "text";
  // The key of the related record a choice of records sends
  target?: string;
  // Left empty, the attribute has no value
  nullable?: boolean;
}

// A value the form does not show, sent back unchanged when it updates the record
export interface KeptValue {
  field: string;
  // The key of the related record(s), and the attributes of the links to them
  target?: string;
  many?: boolean;
  links?: string[];
}

const isBool = (type?: string): boolean => ["bool", "boolean"].includes((type || "").toLowerCase());

const toValue = (type: string | undefined, raw: unknown): any => {
  const text = typeof raw === "string" ? raw : "";
  switch ((type || "str").toLowerCase()) {
    case "int":
    case "integer":
      return parseInt(text, 10);
    case "float":
    case "double":
    case "decimal":
      return parseFloat(text);
    case "bool":
    case "boolean":
      return typeof raw === "string" && text !== "false";
    default:
      return text;
  }
};

/** The request body of a form. An empty control is left out of a new record, so the backend applies the
    default or reports it missing; in an update it clears a value that may be missing. */
export const formPayload = (fields: FormBlockField[], data: FormData, updating = false): Record<string, any> => {
  const payload: Record<string, any> = {};
  for (const field of fields) {
    const raw = data.getAll(field.name).filter((value) => value !== "");
    if (field.multiple === "list") {
      const items = field.target ? raw : raw.flatMap((value) => String(value).split(",").map((item) => item.trim()));
      const values = items.filter((item) => item !== "").map((item) => toValue(field.type, item));
      if (values.length > 0 || updating) payload[field.field] = values;
      continue;
    }
    const value = field.multiple === "text" ? raw.join(", ") : toValue(field.type, raw[0]);
    if (value === "" || (typeof value === "number" && Number.isNaN(value))) {
      if (updating && field.nullable) payload[field.field] = null;
      continue;
    }
    payload[field.field] = value;
  }
  return payload;
};

const relatedKeys = (record: any, { field, target }: { field: string; target?: string }): any[] =>
  (Array.isArray(record[field]) ? record[field] : []).map((item: any) => item?.[target as string]);

const relatedKey = (record: any, { field, target }: { field: string; target?: string }): any =>
  record[`${field}_id`] ?? record[field]?.[target as string] ?? null;

/** The values of the record that an update needs and the form does not show. */
export const keptPayload = (kept: KeptValue[], record: any): Record<string, any> => {
  const payload: Record<string, any> = {};
  for (const value of kept) {
    if (value.links) {
      payload[value.field] = (record[`${value.field}_links`] ?? []).map((link: any) => ({
        target: link.target ?? link[`${value.field}_id`],
        ...Object.fromEntries(value.links!.map((name) => [name, link[name]])),
      }));
    } else if (value.target) {
      payload[value.field] = value.many ? relatedKeys(record, value) : relatedKey(record, value);
    } else if (record[value.field] !== undefined) {
      payload[value.field] = record[value.field];
    }
  }
  return payload;
};

/** The values of a record as the controls of a form hold them: text, a list of texts, or true/false. */
export const initialValues = (fields: FormBlockField[], record: any): Record<string, any> => {
  const initial: Record<string, any> = {};
  const text = (value: any): string => (value === null || value === undefined ? "" : String(value));
  for (const field of fields) {
    const value = record[field.field];
    if (field.target) {
      initial[field.name] = field.multiple ? relatedKeys(record, field).map(text) : text(relatedKey(record, field));
    } else if (field.multiple) {
      initial[field.name] = Array.isArray(value) ? value.map(text) : text(value).split(", ").filter(Boolean);
    } else if (isBool(field.type)) {
      initial[field.name] = value === true;
    } else if (["datetime", "time"].includes((field.type || "").toLowerCase())) {
      initial[field.name] = text(value).replace(/\..*$/, ""); // A control takes no microseconds
    } else {
      initial[field.name] = text(value);
    }
  }
  return initial;
};
