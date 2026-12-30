// The data side of the runtime blocks: nested field values, filter expressions,
// the rows of a response and the URL of an endpoint.
import { API_BASE_URL, apiUrl } from "../../api/generated/client";

export const isNestedField = (field?: string): boolean => !!field && field.includes(".");

export const getNestedValue = (obj: any, path: string): any => {
  if (!path || !obj) return undefined;
  if (!path.includes(".")) return obj[path];
  const parts = path.split(".");
  let value = obj;
  for (const part of parts) {
    if (value == null) return undefined;
    if (Array.isArray(value)) value = value[0];
    if (value == null) return undefined;
    value = value[part];
  }
  return value;
};

type FilterOperator = "eq" | "neq" | "gt" | "gte" | "lt" | "lte" | "contains" | "in" | "notin" | "any";

interface FilterCondition {
  field: string;
  op: FilterOperator;
  value: any;
}

export interface ParsedFilter {
  conditions: FilterCondition[];
  hasNestedFields: boolean;
  serverCompatible: boolean;
  queryParams: Record<string, string>;
}

const normalizeFilterInput = (filter: unknown): unknown => {
  if (filter === null || filter === undefined) return null;
  if (typeof filter === "string") {
    const trimmed = filter.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  if (Array.isArray(filter) || typeof filter === "object") return filter;
  return String(filter);
};

const parseScalar = (value: string): any => {
  const trimmed = value.trim();
  if (trimmed.length === 0) return "";
  if ((trimmed.startsWith("'") && trimmed.endsWith("'")) || (trimmed.startsWith("\"") && trimmed.endsWith("\""))) {
    return trimmed.slice(1, -1);
  }
  if (/^(true|false)$/i.test(trimmed)) return trimmed.toLowerCase() === "true";
  if (/^-?\d+(\.\d+)?$/.test(trimmed)) return Number(trimmed);
  if (/^null$/i.test(trimmed)) return null;
  return trimmed;
};

// `text` with its quoted values and lists blanked out, at the same length: what is left holds the operators
// and separators. A quote opens only where a value starts, so the apostrophe of O'Brien is text.
const maskValues = (text: string): string => {
  let masked = text.replace(
    /((?:^|[=<>~:,;([]|&&|\b(?:in|contains|and)\b)\s*)('[^']*'|"[^"]*")/gi,
    (_, before, quoted) => before + "_".repeat(quoted.length)
  );
  // The innermost lists first, until none is left.
  for (let previous = ""; masked !== previous; ) {
    previous = masked;
    masked = masked.replace(/\([^()]*\)|\[[^[\]]*\]/g, (list) => "_".repeat(list.length));
  }
  return masked;
};

const splitOutsideValues = (text: string, separator: RegExp): string[] => {
  const parts: string[] = [];
  let start = 0;
  maskValues(text).replace(separator, (found, offset: number) => {
    parts.push(text.slice(start, offset));
    start = offset + found.length;
    return found;
  });
  return [...parts, text.slice(start)];
};

const parseList = (value: string): any[] => {
  const trimmed = value.trim();
  const inner =
    (trimmed.startsWith("(") && trimmed.endsWith(")")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))
      ? trimmed.slice(1, -1)
      : trimmed;
  if (!inner.trim()) return [];
  return splitOutsideValues(inner, /,/g).map((item) => parseScalar(item));
};

const normalizeOperator = (op: string): FilterOperator => {
  const normalized = op.trim().toLowerCase();
  if (normalized === "==" || normalized === "=") return "eq";
  if (normalized === "!=") return "neq";
  if (normalized === ">") return "gt";
  if (normalized === ">=") return "gte";
  if (normalized === "<") return "lt";
  if (normalized === "<=") return "lte";
  if (normalized === "~" || normalized === "~=" || normalized === "contains") return "contains";
  if (normalized === "in") return "in";
  if (normalized === "not in") return "notin";
  return "eq";
};

const parseFilterObject = (obj: any): FilterCondition[] => {
  if (!obj) return [];
  if (Array.isArray(obj)) {
    return obj.flatMap((entry) => parseFilterObject(entry));
  }
  if (typeof obj !== "object") return [];
  if ("field" in obj && "value" in obj) {
    const op = normalizeOperator(obj.op || obj.operator || "=");
    const value = obj.value;
    return [{ field: String(obj.field), op, value }];
  }
  return Object.entries(obj).map(([key, value]) => {
    const op = Array.isArray(value) ? "in" : "eq";
    return { field: key, op, value } as FilterCondition;
  });
};

const isLikelyQueryString = (raw: string): boolean => {
  if (!raw.includes("=") || raw.startsWith("(")) return false;
  if (/==|!=|>=|<=|>|<|~|\|\|/.test(raw)) return false;
  if (/\s/.test(raw)) return false;
  return true;
};

const parseQueryString = (raw: string): FilterCondition[] => {
  const query = raw.startsWith("?") ? raw.slice(1) : raw;
  const params = new URLSearchParams(query);
  const valuesMap: Record<string, string[]> = {};
  params.forEach((value, key) => {
    if (!valuesMap[key]) valuesMap[key] = [];
    valuesMap[key].push(value);
  });
  return Object.entries(valuesMap).map(([field, values]) => {
    if (values.length > 1) {
      return { field, op: "in", value: values.map(parseScalar) };
    }
    return { field, op: "eq", value: parseScalar(values[0]) };
  });
};

const parseConditionString = (expr: string): FilterCondition | null => {
  const trimmed = expr.trim();
  if (!trimmed) return null;

  const findOperator = (text: string) =>
    text.match(/^([^=<>!~:]+?)\s+(not\s+in|in|contains)\s+(.+)$/i) ||
    text.match(/^(.+?)\s*(==|=|!=|>=|<=|>|<|~=|~|:)\s*(.+)$/);
  const match = findOperator(maskValues(trimmed));
  // A comparison this syntax cannot read, such as "(a > 1) or (b > 2)", lets no row through instead of all.
  if (!match) return findOperator(trimmed) ? { field: trimmed, op: "in", value: [] } : null;

  const op = normalizeOperator(match[2] === ":" ? "=" : match[2].replace(/\s+/g, " "));
  const value = trimmed.slice(-match[3].length);
  const field = trimmed.slice(0, match[1].length).trim();
  return { field, op, value: op === "in" || op === "notin" ? parseList(value) : parseScalar(value) };
};

const isReadable = ({ op, value }: FilterCondition): boolean => !(op === "in" && Array.isArray(value) && value.length === 0);

interface ReadExpression {
  conditions: FilterCondition[];
  /** Every part of the text is a condition; one that is not is left out of `conditions`. */
  isWhole: boolean;
}

const readCondition = (part: string): ReadExpression => {
  const condition = parseConditionString(part);
  return condition ? { conditions: [condition], isWhole: isReadable(condition) } : { conditions: [], isWhole: false };
};

// "a = 1 or b = 2" is one condition that any of its groups can meet; "title = War or Peace" is a value with a word in it.
const readExpression = (raw: string): ReadExpression => {
  const sides = splitOutsideValues(raw, /\|\||\bor\b/gi);
  const groups = sides.length > 1 ? sides.map(readExpression) : [];
  if (groups.length > 0 && groups.every(({ isWhole }) => isWhole)) {
    return { conditions: [{ field: "or", op: "any", value: groups.map(({ conditions }) => conditions) }], isWhole: true };
  }
  const parts = splitOutsideValues(raw, /&&|\band\b|;|,/gi)
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => (part.startsWith("(") && /^_+$/.test(maskValues(part)) ? readExpression(part.slice(1, -1)) : readCondition(part)));
  return { conditions: parts.flatMap(({ conditions }) => conditions), isWhole: parts.length > 0 && parts.every(({ isWhole }) => isWhole) };
};

const buildQueryParams = (conditions: FilterCondition[]): Record<string, string> => {
  const params: Record<string, string> = {};
  conditions.forEach((condition) => {
    if (!condition.field) return;
    const value = condition.value;
    if (value === undefined || value === null) return;
    if (Array.isArray(value)) return;
    params[condition.field] = String(value);
  });
  return params;
};

const readsNestedField = ({ field, op, value }: FilterCondition): boolean =>
  op === "any" ? value.flat().some(readsNestedField) : isNestedField(field);

export const parseFilterExpression = (filter: unknown): ParsedFilter | null => {
  const normalized = normalizeFilterInput(filter);
  if (!normalized) return null;

  let conditions: FilterCondition[] = [];
  if (typeof normalized === "string") {
    const raw = normalized.trim();
    if (!raw) return null;
    if ((raw.startsWith("{") && raw.endsWith("}")) || (raw.startsWith("[") && raw.endsWith("]"))) {
      try {
        const parsed = JSON.parse(raw);
        conditions = parseFilterObject(parsed);
      } catch {
        conditions = [];
      }
    }
    if (!conditions.length && isLikelyQueryString(raw)) {
      conditions = parseQueryString(raw);
    }
    if (!conditions.length) {
      conditions = readExpression(raw).conditions;
    }
  } else {
    conditions = parseFilterObject(normalized);
  }

  conditions = conditions.filter((cond) => !!cond.field);
  if (!conditions.length) return null;

  const hasNestedFields = conditions.some(readsNestedField);
  const serverCompatible =
    conditions.every((cond) => cond.op === "eq") &&
    !hasNestedFields &&
    conditions.every((cond) => {
      const value = cond.value;
      return !Array.isArray(value) && (value === null || ["string", "number", "boolean"].includes(typeof value));
    });

  return {
    conditions,
    hasNestedFields,
    serverCompatible,
    queryParams: serverCompatible ? buildQueryParams(conditions) : {},
  };
};

// ISO 8601 date or date-time, as the backend serialises date and datetime attributes.
const ISO_DATE_PATTERN = /^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$/;

export const parseIsoDate = (text: string): number | null => {
  if (!ISO_DATE_PATTERN.test(text)) return null;
  const parsed = Date.parse(text);
  return Number.isNaN(parsed) ? null : parsed;
};

// A time alone, with or without its seconds: the API writes them, a time picker does not.
const TIME_PATTERN = /^\d{2}:\d{2}(:\d{2}(\.\d+)?)?$/;

const parseDateOrTime = (text: string): number | null =>
  parseIsoDate(TIME_PATTERN.test(text) ? `1970-01-01T${text}` : text);

// "today", "today-7", "today+30": the day so many days from today, which a condition on a date can name.
const RELATIVE_DAY = /^today(?:\s*([+-])\s*(\d+))?$/i;

/** The calendar day a relative day stands for, as the API writes a date ("2026-12-25"); any other value as it is. */
export const resolveDay = (value: any, now: Date = new Date()): any => {
  const named = typeof value === "string" ? RELATIVE_DAY.exec(value.trim()) : null;
  if (!named) return value;
  const day = new Date(now.getFullYear(), now.getMonth(), now.getDate() + Number(`${named[1] ?? "+"}${named[2] ?? 0}`));
  const two = (part: number) => String(part).padStart(2, "0");
  return `${day.getFullYear()}-${two(day.getMonth() + 1)}-${two(day.getDate())}`;
};

// A day alone ("2026-12-25"). A date with a time is compared with it as with the whole day, of the calendar where
// the app is used: it "is" that day from midnight to midnight, and is "after" it from the next midnight on.
const BARE_DAY = /^\d{4}-\d{2}-\d{2}$/;
const isBareDay = (value: any): value is string => typeof value === "string" && BARE_DAY.test(value.trim());
const hasTime = (value: any): value is string =>
  typeof value === "string" && value.includes("T") && parseIsoDate(value.trim()) !== null;

/** The first moment, in local time, of the day `days` after a bare day. */
const dayStart = (day: string, days = 0): number => {
  const [year, month, date] = day.trim().split("-").map(Number);
  return new Date(year, month - 1, date + days).getTime();
};

const isWithinDay = (moment: string, day: string): boolean => {
  const at = parseIsoDate(moment.trim())!;
  return at >= dayStart(day) && at < dayStart(day, 1);
};

const toNumberOrDate = (value: any): number | null => {
  if (value === null || value === undefined) return null;
  if (typeof value === "number" && !Number.isNaN(value)) return value;
  if (value instanceof Date) return value.getTime();
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (trimmed.length === 0) return null;
    if (/^-?\d+(\.\d+)?$/.test(trimmed)) return Number(trimmed);
    return parseDateOrTime(trimmed);
  }
  return null;
};

const normalizeForEquality = (value: any): any => {
  // The API writes null for no value, a condition ''
  if (value === null || value === undefined || value === "") return null;
  if (typeof value === "number" || typeof value === "boolean") return value;
  if (value instanceof Date) return value.getTime();
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (/^(true|false)$/i.test(trimmed)) return trimmed.toLowerCase() === "true";
    if (/^-?\d+(\.\d+)?$/.test(trimmed)) return Number(trimmed);
    return parseDateOrTime(trimmed) ?? trimmed.toLowerCase();
  }
  return value;
};

const valuesEqual = (left: any, right: any): boolean => {
  if (isBareDay(right) && hasTime(left)) return isWithinDay(left, right);
  if (isBareDay(left) && hasTime(right)) return isWithinDay(right, left);
  const normalizedLeft = normalizeForEquality(left);
  const normalizedRight = normalizeForEquality(right);
  return normalizedLeft === normalizedRight;
};

const matchValue = (actual: any, expected: any): boolean => {
  const actualValues = Array.isArray(actual) ? actual : [actual];
  const expectedValues = Array.isArray(expected) ? expected : [expected];
  return actualValues.some((left) => expectedValues.some((right) => valuesEqual(left, right)));
};

/** What a condition compares: one value or, through a to-many relation, one of each related record. */
const conditionValues = (item: any, path: string): any[] =>
  item?.[path] !== undefined
    ? [item[path]].flat()
    : path.split(".").reduce((values: any[], key) => values.flatMap((value) => value?.[key]), [item]);

// Any of the values may match; "is not" and "not in" ask that none does.
const evaluateCondition = (item: any, condition: FilterCondition): boolean => {
  if (condition.op === "any") {
    return condition.value.some((group: FilterCondition[]) => group.every((one) => evaluateCondition(item, one)));
  }
  const actual = conditionValues(item, condition.field);
  // Only a date is compared with a day: a note that says "today" is still found by that word
  const dated = actual.some((value) => typeof value === "string" && parseIsoDate(value.trim()) !== null);
  const expected = !dated ? condition.value
    : Array.isArray(condition.value) ? condition.value.map((value) => resolveDay(value)) : resolveDay(condition.value);

  switch (condition.op) {
    case "eq":
      return matchValue(actual, expected);
    case "neq":
      return !matchValue(actual, expected);
    case "contains": {
      const expectedText = Array.isArray(expected) ? expected.join(" ") : String(expected ?? "");
      return actual.some((value) => String(value ?? "").toLowerCase().includes(expectedText.toLowerCase()));
    }
    case "in": {
      if (!Array.isArray(expected)) return matchValue(actual, expected);
      return expected.some((value) => matchValue(actual, value));
    }
    case "notin": {
      if (!Array.isArray(expected)) return !matchValue(actual, expected);
      return !expected.some((value) => matchValue(actual, value));
    }
    case "gt":
    case "gte":
    case "lt":
    case "lte": {
      return actual.some((value) => {
        if (hasTime(value) && isBareDay(expected)) {
          const at = parseIsoDate(value.trim())!;
          if (condition.op === "gt") return at >= dayStart(expected, 1);
          if (condition.op === "gte") return at >= dayStart(expected);
          return condition.op === "lt" ? at < dayStart(expected) : at < dayStart(expected, 1);
        }
        const left = toNumberOrDate(value);
        const right = toNumberOrDate(expected);
        if (left === null || right === null) return false;
        if (condition.op === "gt") return left > right;
        if (condition.op === "gte") return left >= right;
        if (condition.op === "lt") return left < right;
        return left <= right;
      });
    }
    default:
      return true;
  }
};

export const applyFilter = (data: any[], parsed: ParsedFilter | null): any[] => {
  if (!parsed || !parsed.conditions.length) return data;
  return (data || []).filter((item) => parsed.conditions.every((condition) => evaluateCondition(item, condition)));
};

/**
 * The rows of a data endpoint's response: the JSON array itself, or the array an
 * object holds under one of ROW_KEYS, else under its first array-valued key
 * (so `{"total": 3, "rows": [...]}` works too). Any other payload has no rows.
 */
export const ROW_KEYS = ["data", "results", "items", "records", "list"];

export const extractRows = (payload: any): any[] => {
  if (Array.isArray(payload)) return payload;
  if (payload && typeof payload === "object") {
    let foundKey = ROW_KEYS.find((key) => Array.isArray(payload[key]));
    if (!foundKey) {
      foundKey = Object.keys(payload).find((key) => Array.isArray(payload[key]));
    }
    if (foundKey) return payload[foundKey];
  }
  return [];
};

/** The backend's base URL (VITE_API_URL, without a trailing slash). */
export const backendBase = (): string => API_BASE_URL;

/** An endpoint as a URL: a path is joined to the backend's base, an http(s) URL is kept. */
export const backendUrl = (endpoint: string): string => apiUrl(endpoint);

const normalizeSearchPath = (pathname: string): string => {
  if (pathname.endsWith("/search") || pathname.endsWith("/search/")) {
    return pathname.endsWith("/") ? pathname : `${pathname}/`;
  }
  const base = pathname.endsWith("/") ? pathname : `${pathname}/`;
  return `${base}search/`;
};

const canUseSearchEndpoint = (pathname: string): boolean => {
  if (pathname.includes("/search/") || pathname.endsWith("/search")) return false;
  const segments = pathname.split("/").filter(Boolean);
  return segments.length === 1;
};

/**
 * The request a chart sends: the endpoint's path and its query parameters, for
 * apiRequest (which joins the backend's base URL once). For the class's CRUD list it
 * may ask for detailed rows and send a server-compatible filter as query parameters
 * (to `/<class>/search/` when `preferSearch`). A custom endpoint (`DataBinding.endpoint`,
 * flagged `custom`) is fetched as written: its route knows neither, so the filter is
 * only applied to the rows it returns.
 */
export const buildFilteredRequest = (
  endpoint: string,
  options: { detailed?: boolean; filter?: ParsedFilter | null; preferSearch?: boolean; custom?: boolean }
): { path: string; query: Record<string, string> } => {
  const query: Record<string, string> = {};
  if (options.custom) return { path: endpoint, query };
  let path = endpoint;
  if (options.detailed) {
    query.detailed = "true";
  }

  const filter = options.filter;
  const shouldAttachFilters = !!filter?.serverCompatible && Object.keys(filter.queryParams).length > 0;
  if (shouldAttachFilters) {
    const isRelative = !/^https?:\/\//i.test(endpoint);
    const [pathname, search = ""] = endpoint.split(/(?=\?)/);
    if (options.preferSearch && isRelative && canUseSearchEndpoint(pathname)) {
      path = normalizeSearchPath(pathname) + search;
    }
    Object.entries(filter.queryParams).forEach(([key, value]) => {
      if (value !== "") {
        query[key] = value;
      }
    });
  }
  return { path, query };
};

/** The URL of `buildFilteredRequest`'s request. */
export const buildFilteredUrl = (
  endpoint: string,
  options: { detailed?: boolean; filter?: ParsedFilter | null; preferSearch?: boolean; custom?: boolean }
): string => {
  const { path, query } = buildFilteredRequest(endpoint, options);
  return apiUrl(path, query);
};
