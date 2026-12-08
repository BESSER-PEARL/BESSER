// A readable label for an identifier: "unit_price" -> "Unit price", "orderDate" -> "Order date";
// an acronym ("customerID" -> "Customer ID", "PCMember" -> "PC member") and words already spaced keep their capitals.
export const humanize = (value: string): string => {
  if (!value) {
    return "";
  }
  return value
    .replace(/[_-]+/g, " ")
    .replace(/([A-Z]+)([A-Z][a-z])/g, (_, acronym, word) => `${acronym} ${word.toLowerCase()}`)
    .replace(/([a-z])([A-Z])(?=[a-z])/g, (_, before, capital) => `${before} ${capital.toLowerCase()}`)
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^./, (str) => str.toUpperCase());
};

const TEMPORAL_FORMATS: Record<string, Intl.DateTimeFormatOptions> = {
  date: { dateStyle: "medium" },
  datetime: { dateStyle: "medium", timeStyle: "short" },
  time: { timeStyle: "short" },
};

// The API's ISO text as a local Date: a date alone is that calendar day, not UTC midnight.
const parseTemporal = (text: string, type: string): Date | null => {
  const time = type === "time" ? /^(\d{2}):(\d{2})(?::(\d{2}))?/.exec(text) : null;
  if (time) {
    return new Date(1970, 0, 1, Number(time[1]), Number(time[2]), Number(time[3] ?? 0));
  }
  const day = /^(\d{4})-(\d{2})-(\d{2})$/.exec(text);
  if (day) {
    return new Date(Number(day[1]), Number(day[2]) - 1, Number(day[3]));
  }
  // Not every browser parses more than three fraction digits.
  const date = type === "time" ? null : new Date(text.replace(/(\.\d{3})\d+/, "$1"));
  return date && !isNaN(date.getTime()) ? date : null;
};

// A value as a person reads it, by the type of its attribute; text it cannot read is shown as is.
export const formatValue = (value: any, type?: string): string => {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "boolean") {
    return value ? "Yes" : "No";
  }
  const kind = (type || "").toLowerCase();
  if (typeof value === "string") {
    if (kind === "enum") {
      return humanize(value);
    }
    const date = TEMPORAL_FORMATS[kind] ? parseTemporal(value, kind) : null;
    return date ? new Intl.DateTimeFormat(undefined, TEMPORAL_FORMATS[kind]).format(date) : value;
  }
  if (typeof value === "number") {
    return String(value);
  }
  if (value instanceof Date) {
    return value.toLocaleString();
  }
  return JSON.stringify(value);
};
