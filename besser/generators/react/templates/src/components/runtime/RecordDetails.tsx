import React from "react";
import { Link } from "react-router-dom";
import { LOADING_TEXT } from "./DataMessage";
import { formatValue, humanize } from "./humanize";
import { useRecord } from "./recordContext";
import { recordPath } from "./recordPath";
import "./RecordDetails.css";

export interface DetailField {
  column_type: string;
  field: string;
  label?: string;
  type?: string;
  // Of a related record: the attribute that labels it, its key, and the page that shows it
  lookup_field?: string;
  lookup_type?: string;
  target_field?: string;
  screen_path?: string;
}

export interface RecordDetailsProps {
  id: string;
  entity?: string;
  // The attribute that names the record in the heading; without one it shows the class
  titleField?: string;
  titleType?: string;
  fields?: DetailField[];
  className?: string;
}

const EMPTY = "–";

const relatedRecord = (related: any, field: DetailField): React.ReactNode => {
  const key = recordPath(related, field.target_field ? [field.target_field] : undefined);
  const label = formatValue(related[field.lookup_field ?? ""], field.lookup_type) || key;
  return field.screen_path && key ? <Link to={`${field.screen_path}/${key}`}>{label}</Link> : label;
};

const fieldValue = (record: any, field: DetailField): React.ReactNode => {
  const value = record[field.field];
  if (field.column_type !== "lookup") return formatValue(value, field.type) || EMPTY;
  const related = (Array.isArray(value) ? value : [value]).filter((item) => item && typeof item === "object");
  if (related.length === 0) return EMPTY;
  return related.map((item, index) => (
    <React.Fragment key={index}>{index > 0 && ", "}{relatedRecord(item, field)}</React.Fragment>
  ));
};

/** The fields of the open record of a record page. */
export const RecordDetails: React.FC<RecordDetailsProps> = ({ id, entity, titleField, titleType, fields, className }) => {
  const open = useRecord();
  const name = humanize(entity ?? open.cls ?? "record").toLowerCase();
  const messages: Record<string, string> = {
    none: `No ${name} is open.`,
    loading: LOADING_TEXT,
    missing: `This ${name} does not exist any more.`,
    several: `Several records have this address. Open the ${name} from its list again.`,
    error: `This ${name} could not be loaded. Reload the page to try again.`,
  };
  return (
    <section id={id} className={`record-details bsr-runtime ${className ?? ""}`.trim()} data-status={open.status}>
      {open.status === "ready" ? (
        <>
          <h2 className="record-title">{formatValue(open.record[titleField ?? ""], titleType) || humanize(name)}</h2>
          <dl className="record-fields">
            {(fields ?? []).map((field) => (
              <div key={field.field} className="record-field">
                <dt>{humanize(field.label ?? field.field)}</dt>
                <dd>{fieldValue(open.record, field)}</dd>
              </div>
            ))}
          </dl>
        </>
      ) : (
        <p className="record-message" role="status">{messages[open.status]}</p>
      )}
    </section>
  );
};
