import React, { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { applyFilter, parseFilterExpression } from "./bindingData";
import { DataMessage, FAILED_TEXT, LOADING_TEXT } from "./DataMessage";
import { Badge, formatField, imageSource } from "./FieldValue";
import { humanize } from "./humanize";
import { recordPath, recordQuery } from "./recordPath";
import { useRecords } from "./useRecords";
import { sortRows } from "../table/tableData";
import "./CardListBlock.css";

export interface CardListOptions {
  layout?: "cards" | "list";
  titleField?: string;
  subtitleField?: string;
  badgeField?: string;
  // The literals of an enumeration shown as the badge
  badgeOptions?: string[];
  imageField?: string;
  // The types of these attributes, by name
  fieldTypes?: Record<string, string>;
  sortField?: string;
  sortDirection?: "asc" | "desc";
  // Route of the record page a click opens; the record's key is added to it
  rowScreenPath?: string;
}

interface Props {
  id: string;
  list?: CardListOptions;
  dataBinding?: Record<string, any>;
  className?: string;
}

// How many records are shown at first, and added by "Show more"
const STEP = 24;

export const CardListBlock: React.FC<Props> = ({ id, list = {}, dataBinding, className }) => {
  const navigate = useNavigate();
  const [limit, setLimit] = useState(STEP);
  const filter = useMemo(() => parseFilterExpression(dataBinding?.filter_expression), [dataBinding?.filter_expression]);
  const { rows, failed, gone, retry } = useRecords(dataBinding, Boolean(filter?.hasNestedFields));
  const types = list.fieldTypes ?? {};
  const records = useMemo(() => {
    const kept = applyFilter(rows ?? [], filter);
    return list.sortField
      ? sortRows(kept, { field: list.sortField, type: types[list.sortField] }, list.sortDirection ?? "asc")
      : kept;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, filter, list.sortField, list.sortDirection]);
  const text = (record: any, field?: string) => (field ? formatField(record[field], types[field]) : "");

  const card = (record: any, index: number) => {
    const key = recordPath(record, dataBinding?.row_key_fields);
    const query = recordQuery(record, dataBinding?.row_type_field);
    const image = list.imageField ? imageSource(record[list.imageField]) : undefined;
    const content = (
      <>
        {list.imageField && <span className="card-list-image">{image && <img src={image} alt="" loading="lazy" />}</span>}
        <span className="card-list-text">
          <span className="card-list-title">{text(record, list.titleField) || `#${key ?? index + 1}`}</span>
          {list.subtitleField && <span className="card-list-subtitle">{text(record, list.subtitleField)}</span>}
        </span>
        {list.badgeField && <Badge value={record[list.badgeField]} type={types[list.badgeField]} options={list.badgeOptions} />}
      </>
    );
    return (
      <li key={key ? key + query : index}>
        {list.rowScreenPath && key ? (
          <button type="button" className="card-list-item"
                  onClick={() => navigate(`${list.rowScreenPath!.replace(/\/$/, "")}/${key}${query}`)}>
            {content}
          </button>
        ) : (
          <div className="card-list-item">{content}</div>
        )}
      </li>
    );
  };

  if (gone) return null;
  const entity = humanize(dataBinding?.entity || "").toLowerCase();
  return (
    <div id={id} className={className ? `card-list bsr-runtime ${className}` : "card-list bsr-runtime"}>
      {failed && <DataMessage text={FAILED_TEXT} onRetry={retry} />}
      {!failed && !rows && <DataMessage text={LOADING_TEXT} />}
      {!failed && rows && records.length === 0 && (
        <p className="card-list-note">{`No ${entity || "record"} to show.`}</p>
      )}
      <ul className={list.layout === "list" ? "card-list-rows" : "card-list-cards"}>
        {records.slice(0, limit).map(card)}
      </ul>
      {records.length > limit && (
        <button type="button" className="card-list-more" onClick={() => setLimit(limit + STEP)}>
          {`Show more (${records.length - limit})`}
        </button>
      )}
    </div>
  );
};
