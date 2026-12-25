import { apiRequest } from "../../api/generated/client";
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
  const { path, query } = buildFilteredRequest(endpoint, {
    detailed,
    filter: searched ? parsedFilter : null,
    preferSearch: searched,
    custom: Boolean(customEndpoint),
  });
  return applyFilter(extractRows(await apiRequest<unknown>("GET", path, { query })), parsedFilter);
};
