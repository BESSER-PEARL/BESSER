// The values of a table: what a column shows of a row, and how a column's values are filtered, ordered and exported.
import { getNestedValue, parseIsoDate } from "../runtime/bindingData";
import { type FieldFormat, formatField } from "../runtime/FieldValue";
import { evaluateFormula } from "../runtime/formula";
import { formatValue } from "../runtime/humanize";

export interface DataColumn {
  field: string;
  type?: string;
  columnType?: string;
  lookupField?: string;
  relationshipKey?: string;
  expression?: string;
  format?: FieldFormat;
  /** The type of each value of a "list" column. */
  itemType?: string;
}

/** Tells the columns of a table apart: two can show attributes of the same relation, and a formula's label can
 *  be the name of an attribute. */
export const columnKey = (column: DataColumn): string => {
  if (column.columnType === "expression") return `=${column.field}`;
  return column.columnType === "lookup" ? `${column.field}.${column.lookupField}` : column.field;
};

/** The column of a key; the name of its attribute or relation alone finds it too. */
export const findColumn = <Column extends DataColumn>(columns: Column[], key: string): Column | undefined =>
  columns.find((column) => columnKey(column) === key) ?? columns.find((column) => column.field === key);

/** The values a cell shows: one, or one of each related record. */
export const getCellValues = (row: any, column: DataColumn): any[] => {
  if (column.type !== "list") return [getCellValue(row, column)];
  const related = row[column.field];
  return Array.isArray(related)
    ? related.map((item) => item?.[column.lookupField ?? ""]).filter((value) => value !== null && value !== undefined)
    : [];
};

/** What a cell shows, as text. */
export const getCellText = (row: any, column: DataColumn): string =>
  getCellValues(row, column).map((value) => formatField(value, column.itemType ?? column.type, column.format)).join(", ");

/** The value a column shows of a row; for a relation, the lookup field of the related record(s). */
export const getCellValue = (row: any, column: DataColumn): any => {
  if (column.columnType === "expression") {
    return evaluateFormula(column.expression ?? "", row);
  }
  if (column.columnType !== "lookup" || !column.lookupField) {
    return row[column.field];
  }
  if (column.type === "list") {
    return getCellValues(row, column).join(", ");
  }
  return (
    (column.relationshipKey ? getNestedValue(row, `${column.relationshipKey}.${column.lookupField}`) : undefined) ??
    getNestedValue(row, `${column.field}.${column.lookupField}`)
  );
};

const isEmpty = (value: any): boolean =>
  value === null || value === undefined || value === "" || (Array.isArray(value) && value.length === 0);

const toNumber = (value: any, type?: string): number | null => {
  if (typeof value === "number" || typeof value === "boolean") return Number(value);
  if (typeof value !== "string") return null;
  return parseIsoDate(type === "time" ? `1970-01-01T${value}` : value);
};

const isNumberText = (value: any): boolean => typeof value === "string" && /^-?\d+(\.\d+)?$/.test(value.trim());

// Negative, 0 or positive. Only an ISO date or time counts as a date: "Room 5" is text, which some browsers
// read as May 2001. Numbers inside a text order by their value ("Room 9" before "Room 12"); two texts that are
// numbers (`numbers`) order by their sign and decimals too.
const compareValues = (left: any, right: any, type?: string, numbers = isNumberText(left) && isNumberText(right)): number => {
  if (numbers) {
    const difference = Number(left) - Number(right);
    // A long id has more digits than a number holds: its text decides.
    if (difference || Number.isSafeInteger(Math.trunc(Number(left)))) return difference;
  }
  const a = toNumber(left, type);
  const b = toNumber(right, type);
  if (a !== null && b !== null) return a - b;
  return String(left).localeCompare(String(right), undefined, { numeric: true, sensitivity: "accent" });
};

/** The rows ordered by a column's values, empty ones last in both directions. */
export const sortRows = (rows: any[], column: DataColumn, direction: "asc" | "desc"): any[] => {
  const cells = rows.map((row) => ({ row, value: getCellValue(row, column) }));
  // One order for the whole column: "9", "9a", "10" are texts, although two of them are numbers.
  const numbers = cells.every(({ value }) => isEmpty(value) || isNumberText(value));
  return cells
    .sort((a, b) => {
      if (isEmpty(a.value) || isEmpty(b.value)) {
        return Number(isEmpty(a.value)) - Number(isEmpty(b.value));
      }
      return compareValues(a.value, b.value, column.type, numbers) * (direction === "asc" ? 1 : -1);
    })
    .map(({ row }) => row);
};

/** Whether a value passes a column filter: "operator:value", "empty", "not_empty" or a text to contain. */
export const matchesFilter = (cellValue: any, filter: string, type?: string): boolean => {
  if (filter === "empty") return isEmpty(cellValue);
  if (filter === "not_empty") return !isEmpty(cellValue);

  const separator = filter.indexOf(":");
  const operator = separator < 0 ? "" : filter.slice(0, separator);
  const searchValue = filter.slice(separator + 1);
  if (!operator || !searchValue) {
    return String(cellValue ?? "").toLowerCase().includes(filter.toLowerCase());
  }
  if (isEmpty(cellValue)) return false;

  const cellText = String(cellValue).toLowerCase();
  const searchText = searchValue.toLowerCase();
  switch (operator) {
    case "contains":
      return cellText.includes(searchText);
    case "equals":
      return cellText === searchText;
    case "starts_with":
      return cellText.startsWith(searchText);
    case "ends_with":
      return cellText.endsWith(searchText);
  }

  // The filter's value is text: a number's column compares it as a number.
  const wanted = typeof cellValue === "number" ? Number(searchValue) : searchValue;
  const order = compareValues(typeof cellValue === "boolean" ? cellText : cellValue, wanted, type);
  switch (operator) {
    case "eq":
      return order === 0;
    case "ne":
      return order !== 0;
    case "gt":
      return order > 0;
    case "gte":
      return order >= 0;
    case "lt":
      return order < 0;
    case "lte":
      return order <= 0;
    default:
      return false;
  }
};

/** The rows one of whose columns shows the searched text, read as the cells show it; a number is also found as it is
 *  typed: "1393" finds "$1,393.00". */
export const searchRows = (rows: any[], columns: DataColumn[], text: string): any[] => {
  const wanted = text.trim().toLowerCase();
  return wanted
    ? rows.filter((row) => columns.some((column) => getCellText(row, column).toLowerCase().includes(wanted)
        || getCellValues(row, column).some((value) => typeof value === "number" && String(value).includes(wanted))))
    : rows;
};

/** White or dark text, whichever can be read on a colour: #rrggbb, or rgb() and rgba() on a white page. */
export const textColorOn = (color: string): string => {
  const hex = /^#([\da-f]{2})([\da-f]{2})([\da-f]{2})/i.exec(color)?.slice(1).map((part) => parseInt(part, 16));
  const [red, green, blue, opacity = 1] = hex ?? color.match(/[\d.]+/g)?.map(Number) ?? [];
  const brightness = (red * 0.299 + green * 0.587 + blue * 0.114) * opacity + 255 * (1 - opacity);
  return brightness > 160 ? "#0f172a" : "#ffffff";
};

// A spreadsheet runs a text that starts with = + - @ as a formula; a leading ' makes it text ("-5" stays a number).
const csvField = (text: string): string => {
  const safe = /^[=+\-@\t\r]/.test(text) && isNaN(Number(text)) ? `'${text}` : text;
  return /[",\r\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
};

/** The rows as CSV text: numbers, dates and times as the API sends them, other values as the cells show them. */
export const toCsv = (rows: any[], columns: Array<DataColumn & { label: string }>): string => {
  const lines = rows.map((row) =>
    columns.map((column) => formatValue(getCellValue(row, column), column.type === "enum" ? "enum" : undefined))
  );
  // The byte order mark tells Excel the file is UTF-8.
  return "\uFEFF" + [columns.map((column) => column.label), ...lines].map((line) => line.map(csvField).join(",")).join("\r\n") + "\r\n";
};
