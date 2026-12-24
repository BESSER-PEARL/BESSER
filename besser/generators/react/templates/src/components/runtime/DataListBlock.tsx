import React, { CSSProperties } from "react";
import { DataMessage, FAILED_TEXT } from "./DataMessage";
import { formatValue } from "./humanize";
import { useRecords } from "./useRecords";

export interface DataSourceConfig {
  name?: string;
  domain?: string;
  // The attributes shown of each record, in order, and their types
  fields?: string[];
  field_types?: Record<string, string>;
  label_field?: string;
  value_field?: string;
  endpoint?: string;
}

export interface DataListBlockProps {
  id: string;
  dataSources?: DataSourceConfig[];
  style?: CSSProperties;
  className?: string;
}

export const DataListBlock: React.FC<DataListBlockProps> = ({ id, dataSources, style, className }) => {
  const source = dataSources?.[0];
  const endpoint = source?.endpoint || (source?.domain ? `/${source.domain.toLowerCase()}/` : undefined);
  const { rows, failed, retry } = useRecords({ endpoint }, false);
  const fields = source?.fields ?? [];

  return (
    <div id={id} style={style} className={className}>
      {failed && <DataMessage text={FAILED_TEXT} onRetry={retry} />}
      <ul>
        {(rows ?? []).map((row, index) => (
          <li key={index}>
            {fields.map((field) => formatValue(row[field], source?.field_types?.[field])).filter(Boolean).join(" · ")}
          </li>
        ))}
      </ul>
    </div>
  );
};
