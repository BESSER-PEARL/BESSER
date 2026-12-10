import React, { CSSProperties, useEffect, useMemo, useState } from "react";
import { apiRequest } from "../../api/generated/client";
import { extractRows, parseFilterExpression } from "./bindingData";
import { TableComponent } from "../table/TableComponent";
import { extensions, stableExtraColumns, TableLinks } from "../../extensions.runtime";

export interface TableBlockProps {
  id: string;
  title?: string;
  options?: Record<string, any>;
  dataBinding?: Record<string, any>;
  styles?: CSSProperties;
  className?: string;
}

const isNestedField = (field?: string): boolean => !!field && field.includes(".");

export const TableBlock: React.FC<TableBlockProps> = ({
  id,
  title,
  options,
  dataBinding,
  styles,
  className,
}) => {
  const [tableData, setTableData] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const endpoint = dataBinding?.endpoint;
    if (!endpoint) return;

    setLoading(true);
    setError(null);

    const hasLookupColumns = (options?.columns || []).some(
      (col: any) => typeof col === "object" && col.column_type === "lookup"
    );
    // The edit form prefills relationship selections (and association-class link
    // attributes) from the detailed response only, so any lookup in the form -
    // not just a displayed lookup column - needs the detailed fetch. Otherwise
    // the form opens with empty selections and a save detaches the relationships.
    const hasLookupFormColumns = ((options as any)?.formColumns ?? (options as any)?.form_columns ?? []).some(
      (col: any) => typeof col === "object" && col && (
        col.column_type === "lookup" || col.columnType === "lookup" || (col.association_class ?? col.associationClass)
      )
    );
    const hasNestedFields = isNestedField(dataBinding?.label_field) || isNestedField(dataBinding?.data_field)
      || Boolean(parseFilterExpression(dataBinding?.filter_expression || dataBinding?.filter)?.hasNestedFields);
    const detailed = hasLookupColumns || hasLookupFormColumns || hasNestedFields;

    apiRequest<unknown>("GET", endpoint, { query: detailed ? { detailed: true } : undefined })
      .then((data) => setTableData(extractRows(data)))
      .catch((err) => {
        console.error("[TableBlock] Error loading data:", err);
        setError("Error loading data");
        setTableData([]);
      })
      .finally(() => setLoading(false));
  }, [dataBinding?.endpoint, dataBinding?.label_field, dataBinding?.data_field, dataBinding?.filter,
      dataBinding?.filter_expression, options?.columns]);

  // What src/extensions.tsx adds to the tables of this class: columns, row buttons, links above it.
  const entity: string | undefined = dataBinding?.entity;
  const extraColumns = stableExtraColumns(entity);
  const extraActions = (entity && extensions.rowActions?.[entity]) || undefined;
  const tableOptions = useMemo(
    () => (extraActions && extraActions.length > 0
      ? { ...(options || {}), rowActions: [...((options as any)?.rowActions ?? []), ...extraActions] }
      : options || {}),
    [options, extraActions]
  );

  if (loading) return <div id={id} className={className}>Loading data...</div>;
  if (error) return <div id={id} className={className}>{error}</div>;

  return (
    <>
      <TableLinks entity={entity} />
      <TableComponent
        id={id}
        title={title}
        data={tableData}
        options={tableOptions}
        styles={styles}
        className={className}
        dataBinding={dataBinding}
        extraColumns={extraColumns}
      />
    </>
  );
};
