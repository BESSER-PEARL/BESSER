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
  // A mandatory link a record can be saved without: what to call the record it leads to
  later?: string;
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

// What a control submits: its text, or the name of a chosen file (the app stores no files)
const textOf = (value: FormDataEntryValue): string => (typeof value === "string" ? value : value.name);

// A number as it was typed ("12", "1.5", "1e3"). A text that is none ("1,5", "12 000", "2.5" for a whole number)
// is sent as it is, so that the server names the field: cut at the first other character it was saved as 1, 12 and 2.
const toNumber = (text: string, whole: boolean): number | string => {
  const typed = text.trim();
  const number = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(typed) ? Number(typed) : NaN;
  return Number.isFinite(number) && (!whole || Number.isInteger(number)) ? number : typed;
};

/** What a control holds, as the attribute's type: a text that is no such value is sent as typed, for the server to name. */
export const toValue = (type: string | undefined, raw: string | undefined): any => {
  const text = raw ?? "";
  switch ((type || "str").toLowerCase()) {
    case "int":
    case "integer":
      return toNumber(text, true);
    case "float":
    case "double":
    case "decimal":
      return toNumber(text, false);
    case "bool":
    case "boolean":
      // A box that is not ticked is "no" and a ticked one submits "on"; a word typed into a text box is the server's to read
      if (raw === undefined || text === "false") return false;
      return text === "true" || text === "on" ? true : text;
    default:
      return text;
  }
};

export interface FormUpdate {
  record: any;
  // What the controls submitted before the user touched them
  untouched: FormData;
}

/** The request body of a form. An empty control is left out of a new record, so the backend applies the
    default or reports it missing. In an update it clears a value that may be missing, and a control the user
    did not change sends the stored value back: not every control can show it (a file, a slider without a value). */
export const formPayload = (fields: FormBlockField[], data: FormData, update?: FormUpdate): Record<string, any> => {
  const payload: Record<string, any> = {};
  const updating = update !== undefined;
  for (const field of fields) {
    const texts = data.getAll(field.name).map(textOf);
    if (update && JSON.stringify(texts) === JSON.stringify(update.untouched.getAll(field.name).map(textOf))) {
      Object.assign(payload, keptPayload([{ field: field.field, target: field.target, many: !!field.multiple }], update.record));
      continue;
    }
    const raw = texts.filter((value) => value !== "");
    if (field.multiple === "list") {
      const items = field.target ? raw : raw.flatMap((value) => value.split(",").map((item) => item.trim()));
      const values = items.filter((item) => item !== "").map((item) => toValue(field.type, item));
      if (values.length > 0 || updating) payload[field.field] = values;
      continue;
    }
    const value = field.multiple === "text" ? raw.join(", ") : toValue(field.type, raw[0]);
    if (value === "") {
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

/** Whether the record, loaded with its related records, has none at this end. */
export const lacksLink = (record: any, field: string): boolean =>
  record?.[field] === null || (Array.isArray(record?.[field]) && record[field].length === 0);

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
