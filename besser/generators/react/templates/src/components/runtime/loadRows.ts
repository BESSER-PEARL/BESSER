import { apiRequest } from "../../api/generated/client";
import { currentDataVersion } from "./dataVersion";
import { applyFilter, buildFilteredRequest, extractRows, isNestedField, ParsedFilter, parseFilterExpression } from "./bindingData";
import { loadRecords, RecordContext } from "./useRecords";

export interface RowsRequest {
  endpoint: string;
  // The endpoint is a DataBinding.endpoint, not the class's CRUD list: fetched as written
  customEndpoint?: boolean;
  filter?: string;
  // The attributes the search route filters by, with their types
  searchFields?: Record<string, string>;
  // The fields that will be read: one of a related record needs the detailed rows
  fields?: (string | undefined)[];
  // On a record page: only the records related to the open one (`data_binding.context`), whose key is `recordKey`
  context?: RecordContext;
  recordKey?: string;
  keyFields?: string[];
}

/** Whether the search route takes a filter: it refuses a value of another type, and a class may have no such route. */
const canSearch = (filter: ParsedFilter | null, searchFields: Record<string, string>): boolean =>
  Boolean(filter?.serverCompatible) && filter!.conditions.every(({ field, value }) => {
    const type = searchFields[field] ?? "";
    if (type.startsWith("str")) return value !== null;
    if (type.startsWith("bool")) return typeof value === "boolean";
    return type.startsWith("int") ? Number.isSafeInteger(value) : type === "float" && typeof value === "number";
  });

// The requests that have no answer yet, by address: charts and cards of one class on a page load its records once
const loading = new Map<string, Promise<unknown>>();

const loadOnce = (path: string, query?: Record<string, string>): Promise<unknown> => {
  // Not what was asked before the last write
  const key = JSON.stringify([currentDataVersion(), path, query]);
  const request = loading.get(key)
    ?? apiRequest<unknown>("GET", path, { query }).finally(() => loading.delete(key));
  loading.set(key, request);
  return request;
};

/** How many records a class has; undefined when the backend does not tell. */
export const loadCount = (endpoint: string): Promise<number | undefined> =>
  loadOnce(`${endpoint}count/`).then((answer: any) => answer?.count, () => undefined);

/** The records a chart or metric card is about. */
export const loadRows = async (
  { endpoint, customEndpoint, filter, searchFields = {}, fields = [], context, recordKey, keyFields = ["id"] }: RowsRequest,
): Promise<any[]> => {
  const parsedFilter = parseFilterExpression(filter);
  if (context) {
    return applyFilter(await loadRecords(endpoint, true, context, recordKey, keyFields), parsedFilter);
  }
  const detailed = fields.some((field) => isNestedField(field)) || Boolean(parsedFilter?.hasNestedFields);
  const searched = !detailed && canSearch(parsedFilter, searchFields);
  // Of the fields that will be read none is set: only the number of records matters, and the backend counts them
  const onlyCounted = fields.length > 0 && !fields.some(Boolean) && !parsedFilter && !customEndpoint;
  const count = onlyCounted ? await loadCount(endpoint) : undefined;
  if (count !== undefined) return Array.from({ length: count }, () => ({}));
  const { path, query } = buildFilteredRequest(endpoint, {
    detailed,
    filter: searched ? parsedFilter : null,
    preferSearch: searched,
    custom: Boolean(customEndpoint),
  });
  return applyFilter(extractRows(await loadOnce(path, query)), parsedFilter);
};
