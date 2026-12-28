// Turns the records a chart is bound to into the rows it draws: { name: <label>, [series name]: <number> }.
import { aggregate, normalizeAggregation, valuesAlong } from "./aggregate";
import { formatValue, humanize } from "./humanize";
import type { RecordContext } from "./useRecords";

export type Period = "day" | "week" | "month" | "year";

export interface ChartSeries {
  // The key of the series in the rows, unique in its chart; `label` is what people read
  name: string;
  label?: string;
  // The chosen colour; without one the theme decides
  color?: string;
  // The chosen colours of the slices or bars of a chart that colours each label
  palette?: string[];
  dataSource?: string;
  endpoint?: string;
  customEndpoint?: boolean;
  labelField?: string;
  // Attribute type of labelField: date, datetime, time, int, float, enum...
  labelType?: string;
  dataField?: string;
  filter?: string;
  searchFields?: Record<string, string>;
  aggregation?: string;
  // Puts date labels together per day, week, month or year
  groupBy?: string;
  // On a record page: only the records related to the open one, told apart by `rowKeyFields`
  context?: RecordContext;
  rowKeyFields?: string[];
}

export type ChartRow = Record<string, any> & { name: string };

const NO_LABEL = "No value";
const PERIODS = ["day", "week", "month", "year"];
const SORTED_TYPES = ["date", "datetime", "time", "int", "float"];
const DAY = 24 * 60 * 60 * 1000;
// A line over more periods than this is drawn without the empty ones.
const MAX_FILLED = 1000;

const isDate = (type?: string): boolean => type === "date" || type === "datetime";

/** Whether the labels of a series can be put together per period. Those of an endpoint of its own have no known type. */
const hasDates = ({ labelType }: ChartSeries): boolean => !labelType || isDate(labelType);

/** A day as "2026-03-02". `Date.parse` alone also reads "Room 5" as a date. */
const isDay = (text: string): boolean => /^\d{4}-\d{2}-\d{2}$/.test(text) && !Number.isNaN(Date.parse(text));

const isoDay = (time: number): string => new Date(time).toISOString().slice(0, 10);

const mondayOf = (day: string): string => {
  const time = Date.parse(day);
  return isoDay(time - ((new Date(time).getUTCDay() + 6) % 7) * DAY);
};

/** The first day of the period a date falls in. Reads the text: a Date would move it to the browser's time zone. */
const periodStart = (value: any, period: Period): string => {
  const day = String(value).slice(0, 10);
  if (!isDay(day)) return String(value);
  if (period === "day") return day;
  if (period === "week") return mondayOf(day);
  return period === "month" ? `${day.slice(0, 7)}-01` : `${day.slice(0, 4)}-01-01`;
};

const nextPeriod = (start: string, period: Period): string => {
  if (period === "day" || period === "week") return isoDay(Date.parse(start) + (period === "day" ? 1 : 7) * DAY);
  const [year, month] = start.split("-").map(Number);
  return isoDay(period === "month" ? Date.UTC(year, month, 1) : Date.UTC(year + 1, 0, 1));
};

/** "Week" in the language of the browser, like the dates. */
const weekName = (): string => {
  const name = new Intl.DisplayNames(undefined, { type: "dateTimeField" }).of("weekOfYear") ?? "week";
  return name.charAt(0).toUpperCase() + name.slice(1);
};

const periodLabel = (start: string, period: Period): string => {
  if (!isDay(start)) return start;
  if (period === "year") return start.slice(0, 4);
  if (period === "month") {
    return new Intl.DateTimeFormat(undefined, { month: "short", year: "numeric", timeZone: "UTC" }).format(new Date(start));
  }
  if (period === "day") return formatValue(start, "date");
  // ISO 8601: a week belongs to the year of its Thursday.
  const thursday = isoDay(Date.parse(start) + 3 * DAY);
  const week = 1 + Math.floor((Date.parse(thursday) - Date.parse(`${thursday.slice(0, 4)}-01-01`)) / (7 * DAY));
  return `${weekName()} ${week}, ${thursday.slice(0, 4)}`;
};

/** How a series is reduced: a field is summed unless it says otherwise, no field counts the records. */
const reductionOf = (series: ChartSeries) => {
  const aggregation = normalizeAggregation(series.aggregation);
  // An endpoint of its own returns rows with a value; the records of a class have none until a field is chosen.
  const field = series.dataField || (series.customEndpoint && aggregation ? "value" : undefined);
  return field && aggregation !== "count" ? { aggregation: aggregation ?? "sum", field } : { aggregation: "count" as const };
};

/** Whether a series has only the name the editor gives a new one ("Series 1"), which says nothing about it. */
export const isUnnamed = ({ label, name }: ChartSeries): boolean => /^Series([ _]?\d+)?$/.test(label || name);

/** What a series shows, for one nobody named: its field, or that it counts. */
export const contentName = (series: ChartSeries): string => {
  const { field } = reductionOf(series);
  return field ? humanize(field.split(".").pop()!) : "Number of records";
};

/** The period the dates of a chart are put together by; its series share the axis, so also the period. */
const periodOf = (series: ChartSeries[]): Period | undefined => {
  const chosen = series.find((one) => hasDates(one) && PERIODS.includes(one.groupBy ?? ""))?.groupBy;
  if (chosen) return chosen as Period;
  // Counting records per timestamp would give a 1 for each of them.
  return series.some((one) => isDate(one.labelType) && reductionOf(one).aggregation === "count") ? "day" : undefined;
};

/** The relations two paths have in common: "products" for "products.category" and "products.price". */
const sharedRelations = (labelPath: string, dataPath?: string): string => {
  const label = labelPath.split(".").slice(0, -1);
  const data = (dataPath ?? "").split(".").slice(0, -1);
  const different = label.findIndex((part, index) => part !== data[index]);
  return label.slice(0, different === -1 ? label.length : different).join(".");
};

/** The labels a series draws, in the order they were met: what each one groups. */
const groupsOf = (series: ChartSeries, rows: any[], period?: Period) => {
  const { field } = reductionOf(series);
  const labelField = series.labelField || "name";
  // Where label and value are of the same related record, each value goes to its own label only.
  const shared = sharedRelations(labelField, field);
  const inShared = (path?: string) => (shared && path ? path.slice(shared.length + 1) : path);
  const items = shared ? rows.flatMap((row) => valuesAlong(row, shared)) : rows;
  const groups = new Map<string, { raw: any; items: any[] }>();
  items.forEach((item) => {
    const labels = valuesAlong(item, inShared(labelField)!).filter((label) => label !== "");
    const keys = new Map(labels.map((label) => [period ? periodStart(label, period) : String(label), label]));
    // A record that leads to several labels (its tags) counts under each; one without a label under none of them.
    (keys.size ? Array.from(keys) : [["", null] as [string, any]]).forEach(([key, raw]) => {
      const group = groups.get(key) ?? { raw, items: [] };
      group.items.push(item);
      groups.set(key, group);
    });
  });
  return { groups, field: inShared(field) };
};

const compareLabels = (a: string, b: string, numeric: boolean): number => {
  if (!a || !b) return a ? -1 : b ? 1 : 0;
  return numeric ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0;
};

/** One row per label, with a value for each series that has records under it. */
export const chartRows = (
  series: ChartSeries[],
  recordsOf: Record<string, any[] | undefined>,
  options: { fillPeriods?: boolean } = {}
): ChartRow[] => {
  const period = periodOf(series);
  const rows = new Map<string, ChartRow>();
  series.forEach((one) => {
    const ownPeriod = hasDates(one) ? period : undefined;
    const { groups, field } = groupsOf(one, recordsOf[one.name] ?? [], ownPeriod);
    groups.forEach(({ raw, items }, key) => {
      if (!rows.has(key)) {
        const text = ownPeriod ? periodLabel(key, ownPeriod) : formatValue(raw, one.labelType);
        rows.set(key, { name: key ? text : NO_LABEL });
      }
      rows.get(key)![one.name] = aggregate(items, reductionOf(one).aggregation, field);
    });
  });

  const keys = Array.from(rows.keys()).filter(isDay).sort();
  if (options.fillPeriods && period && keys.length) {
    const all: string[] = [];
    for (let key = keys[0]; key <= keys[keys.length - 1] && all.length <= MAX_FILLED; key = nextPeriod(key, period)) {
      all.push(key);
    }
    if (all.length <= MAX_FILLED) {
      all.forEach((key) => {
        const row = rows.get(key) ?? { name: periodLabel(key, period) };
        series.forEach((one) => {
          // Nothing happened in that period: a total of 0, but no average.
          if (["count", "sum"].includes(reductionOf(one).aggregation)) row[one.name] ??= 0;
        });
        rows.set(key, row);
      });
    }
  }

  const type = series[0]?.labelType ?? "";
  if (!period && !SORTED_TYPES.includes(type)) return Array.from(rows.values());
  const numeric = !period && (type === "int" || type === "float");
  return Array.from(rows).sort(([a], [b]) => compareLabels(a, b, numeric)).map(([, row]) => row);
};
