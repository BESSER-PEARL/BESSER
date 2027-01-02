// What a person calls a record, for a question or a message about it.
import { formatValue } from "./humanize";

// One value a record shows, in the order it is shown, with its column's label and the type of its attribute.
export interface ShownValue {
  value: any;
  label?: string;
  type?: string;
  /** Shown of a record it is related to: an order shows the name of its customer. */
  related?: boolean;
}

const LONGEST_NAME = 60;
// Text to the API, but not what a person calls a record by
const NOT_A_NAME = ["date", "datetime", "time", "timedelta", "enum"];

const isName = ({ value, type }: ShownValue): boolean =>
  typeof value === "string" && value.trim() !== "" && !NOT_A_NAME.includes((type || "").toLowerCase());

const textOf = ({ value, type }: ShownValue): string => {
  const text = formatValue(value, type).trim();
  return text.length > LONGEST_NAME ? `${text.slice(0, LONGEST_NAME - 1).trimEnd()}…` : text;
};

// "Yes" or "Open" is true of many records
const isState = ({ value, type }: ShownValue): boolean => typeof value === "boolean" || (type || "").toLowerCase() === "enum";

/** The first text of its own a record shows, else its first own date or number; "" when it shows none. */
export const recordName = (values: ShownValue[]): string => {
  const own = values.filter(({ related }) => !related);
  const shown = own.find(isName) ?? own.find((value) => !isState(value) && textOf(value) !== "");
  return shown ? textOf(shown) : "";
};

/** What tells a record from the `others` of the same name: the first value none of them shows, else all that differ. */
export const recordDetails = (values: ShownValue[], others: ShownValue[][]): string => {
  const isIn = (other: ShownValue[], index: number) => formatValue(other[index].value, other[index].type) ===
    formatValue(values[index].value, values[index].type);
  const shown = values.map((value, index) => ({ index, text: textOf(value), label: value.label }))
    .filter(({ index, text }) => text !== "" && !others.every((other) => isIn(other, index)));
  const only = shown.find(({ index }) => !others.some((other) => isIn(other, index)));
  return (only ? [only] : shown).map(({ label, text }) => (label ? `${label}: ${text}` : text)).join(", ");
};

/** The API names a record by its class and key ("PurchaseOrder 1"); ``names`` gives what the reader calls it. */
export const nameRecords = (message: string, names: Record<string, string>): string => {
  const known = Object.keys(names).map((key) => key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (known.length === 0) return message;
  return message.replace(new RegExp(`\\b(?:${known.join("|")})(?![\\w-])`, "g"), (key) => names[key]);
};
