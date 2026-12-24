import { ApiError, apiRequest } from "../../api/generated/client";
import { applyFilter, buildFilteredRequest, extractRows, isNestedField, parseFilterExpression } from "./bindingData";

export interface RowsRequest {
  endpoint: string;
  // The endpoint is a DataBinding.endpoint, not the class's CRUD list: fetched as written
  customEndpoint?: boolean;
  filter?: string;
  // The fields that will be read: one of a related record needs the detailed rows
  fields?: (string | undefined)[];
}

/** The records a chart or metric card is about. */
export const loadRows = async ({ endpoint, customEndpoint, filter, fields = [] }: RowsRequest): Promise<any[]> => {
  const parsedFilter = parseFilterExpression(filter);
  const detailed = fields.some((field) => isNestedField(field)) || Boolean(parsedFilter?.hasNestedFields);
  const { path, query } = buildFilteredRequest(endpoint, {
    detailed,
    filter: parsedFilter,
    preferSearch: !!parsedFilter?.serverCompatible && !detailed,
    custom: Boolean(customEndpoint),
  });
  const payload = await apiRequest<unknown>("GET", path, { query }).catch((error) => {
    // The class has no search route, or the route refuses a value the filter below can compare ("open" for OPEN)
    const refused = error instanceof ApiError && [404, 422].includes(error.status);
    if (path === endpoint || !refused) throw error;
    return apiRequest<unknown>("GET", endpoint);
  });
  return applyFilter(extractRows(payload), parsedFilter);
};
