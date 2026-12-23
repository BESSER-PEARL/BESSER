// Reduces bound records to one number (a metric card's value, a chart bar).
export type Aggregation = "sum" | "avg" | "count" | "min" | "max" | "median" | "first" | "last";

const ALIASES: Record<string, Aggregation> = {
  sum: "sum",
  avg: "avg",
  average: "avg",
  mean: "avg",
  count: "count",
  min: "min",
  minimum: "min",
  max: "max",
  maximum: "max",
  median: "median",
  first: "first",
  last: "last",
};

export const normalizeAggregation = (value?: string | null): Aggregation | undefined =>
  value ? ALIASES[String(value).trim().toLowerCase()] : undefined;

/** The values a path leads to; through a to-many relation there is one per related record. */
export const valuesAlong = (row: any, path: string): any[] => {
  if (row?.[path] !== undefined) return [row[path]].flat().filter((value) => value != null);
  return path
    .split(".")
    .reduce((values: any[], key) => values.flatMap((value) => value?.[key] ?? []), [row]);
};

/** Null when there is nothing to take an average, a minimum... of. */
export const aggregate = (rows: any[], aggregation: Aggregation, field?: string): number | null => {
  if (aggregation === "count") return rows.length;
  const values = rows
    .flatMap((row) => (field ? valuesAlong(row, field) : []))
    .map((value) => (value === "" ? NaN : Number(value)))
    .filter((value) => Number.isFinite(value));
  if (values.length === 0) return aggregation === "sum" ? 0 : null;
  switch (aggregation) {
    case "sum":
      return values.reduce((total, value) => total + value, 0);
    case "avg":
      return values.reduce((total, value) => total + value, 0) / values.length;
    case "min":
      return Math.min(...values);
    case "max":
      return Math.max(...values);
    case "median": {
      const sorted = [...values].sort((a, b) => a - b);
      const middle = Math.floor(sorted.length / 2);
      return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
    }
    case "first":
      return values[0];
    default:
      return values[values.length - 1];
  }
};
