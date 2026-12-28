import React, { CSSProperties, useMemo } from "react";
import { isNestedField, parseFilterExpression } from "./bindingData";
import { DataMessage, FAILED_TEXT, LOADING_TEXT } from "./DataMessage";
import { useRecord } from "./recordContext";
import { savedRecord } from "./recordPath";
import { contextPath, linkAdded, useRecords } from "./useRecords";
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

export const TableBlock: React.FC<TableBlockProps> = ({
  id,
  title,
  options,
  dataBinding,
  styles,
  className,
}) => {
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
  const entity: string | undefined = dataBinding?.entity;
  // The rows a filter or a relation keeps, or an order puts first, are known when all are loaded
  const inParts = Boolean(entity) && dataBinding?.endpoint === `/${entity!.toLowerCase()}/`
    && !dataBinding?.context && !dataBinding?.filter_expression && !dataBinding?.filter
    && !options?.sortField && Object.keys(options?.initialFilters ?? {}).length === 0 && options?.showPagination !== false;
  const { rows, part, failed, gone, retry, recordKey } = useRecords(
    dataBinding, hasLookupColumns || hasLookupFormColumns || hasNestedFields, inParts);

  const open = useRecord();
  // On a record page: a new record starts related to the open one, and a many-to-many row is taken off the list.
  const relation = useMemo(() => {
    const context = dataBinding?.context;
    return context && recordKey !== undefined
      ? {
          end: context.end, recordKey, single: context.single,
          removePath: context.remove && contextPath(context.remove, recordKey),
          linkAdded: (answer: any) => linkAdded(savedRecord(answer, entity), context, recordKey, open),
          // The open record is updated to link a new one, so its values have to be known
          loading: Boolean(context.owner) && open.status !== "ready",
        }
      : undefined;
  }, [dataBinding?.context, recordKey, entity, open]);

  // What src/extensions.tsx adds to the tables of this class: columns, row buttons, links above it.
  const extraColumns = stableExtraColumns(entity);
  const extraActions = (entity && extensions.rowActions?.[entity]) || undefined;
  const tableOptions = useMemo(
    () => (extraActions && extraActions.length > 0
      ? { ...(options || {}), rowActions: [...((options as any)?.rowActions ?? []), ...extraActions] }
      : options || {}),
    [options, extraActions]
  );

  if (gone) return null;
  if (!rows) {
    return (
      <div id={id} style={styles} className={className ? `table-wrapper bsr-runtime ${className}` : "table-wrapper bsr-runtime"}>
        {title && <h3 className="table-title">{title}</h3>}
        <DataMessage text={failed ? FAILED_TEXT : LOADING_TEXT} onRetry={failed ? retry : undefined} />
      </div>
    );
  }

  return (
    <>
      <TableLinks entity={entity} />
      {/* Beside the rows it had: a form that is open in the table keeps what was typed */}
      {failed && <DataMessage text={FAILED_TEXT} onRetry={retry} />}
      <TableComponent
        id={id}
        title={title}
        data={rows}
        part={part}
        liveData
        options={tableOptions}
        styles={styles}
        className={className}
        dataBinding={dataBinding}
        relation={relation}
        extraColumns={extraColumns}
      />
    </>
  );
};
