import { apiRequest } from "../../api/generated/client";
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
  return applyFilter(extractRows(await apiRequest<unknown>("GET", path, { query })), parsedFilter);
};
