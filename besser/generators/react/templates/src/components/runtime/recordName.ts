// What a person calls a record, for a question or a message about it.
import { formatValue } from "./humanize";

// One value a record shows, in the order it is shown, with the type of its attribute.
export interface ShownValue {
  value: any;
  type?: string;
}

const LONGEST_NAME = 60;
// Text to the API, but not what a person calls a record by
const NOT_A_NAME = ["date", "datetime", "time", "enum"];

const isName = ({ value, type }: ShownValue): boolean =>
  typeof value === "string" && value.trim() !== "" && !NOT_A_NAME.includes((type || "").toLowerCase());

/** The first text a record shows, else its first value; "" when it shows none. */
export const recordName = (values: ShownValue[]): string => {
  const shown = values.find(isName) ?? values.find(({ value, type }) => formatValue(value, type).trim() !== "");
  const name = shown ? formatValue(shown.value, shown.type).trim() : "";
  return name.length > LONGEST_NAME ? `${name.slice(0, LONGEST_NAME - 1).trimEnd()}…` : name;
};

/** Everything a record shows, to tell it from another one of the same name. */
export const recordDetails = (values: ShownValue[]): string =>
  values.map(({ value, type }) => formatValue(value, type)).filter((text) => text.trim() !== "").join(", ");

/** The API names a record by its class and key ("PurchaseOrder 1"); ``names`` gives what the reader calls it. */
export const nameRecords = (message: string, names: Record<string, string>): string => {
  const known = Object.keys(names).map((key) => key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (known.length === 0) return message;
  return message.replace(new RegExp(`\\b(?:${known.join("|")})(?![\\w-])`, "g"), (key) => names[key]);
};
