import React, { CSSProperties, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { apiRequest } from "../../api/generated/client";
import { TableActionName, useTableContext } from "../../contexts/TableContext";
import { crudQuestion } from "./crudQuestion";
import { notifyDataChanged } from "./dataVersion";
import { errorText } from "./errorText";
import { humanize } from "./humanize";
import { useRecord } from "./recordContext";

export interface CrudButtonProps {
  id?: string;
  label?: string;
  /** Shown instead of the label, such as an icon. */
  children?: React.ReactNode;
  action: TableActionName;
  // The table bound to the entity: its dialog, endpoint and selected row are used
  tableId?: string;
  // A delete button without a table, on the page of one record: it deletes that record
  onOpenRecord?: boolean;
  entity?: string;
  // Route of the table's page when it is not on this one (create, and a delete with onOpenRecord)
  targetPath?: string;
  confirmMessage?: string;
  className?: string;
  style?: CSSProperties;
}

/**
 * Create / update / delete button of a GUI model. It drives the bound table:
 * create opens the table's Add dialog, update opens its Edit dialog on the
 * selected row, delete removes the selected row after a question - the same
 * requests the table's own controls send. Without a table, a delete button on
 * the page of one record deletes that record.
 */
export const CrudButton: React.FC<CrudButtonProps> = ({
  id,
  label,
  children,
  action,
  tableId = "",
  onOpenRecord = false,
  entity,
  targetPath,
  confirmMessage,
  className,
  style,
}) => {
  const { runTableAction } = useTableContext();
  const navigate = useNavigate();
  const { key } = useLocation();
  const open = useRecord();
  const [message, setMessage] = useState<string | null>(null);

  // Deletes the record of the page after a question, then leaves the page; a refusal is said beside the button
  const deleteOpenRecord = () => {
    const name = humanize(entity || open.cls || "record").toLowerCase();
    if (!open.record) {
      setMessage(`There is no ${name} to delete here.`);
      return;
    }
    if (!window.confirm(crudQuestion(confirmMessage, "", `Delete this ${name}? This cannot be undone.`))) return;
    apiRequest("DELETE", `/${(open.cls || "").toLowerCase()}/${open.id}/${open.query ?? ""}`)
      .then(() => {
        // Opened by its address, the page has none of the app before it: "default" is the key of such a page
        if (key === "default") navigate(targetPath || "/", { replace: true });
        else navigate(-1);
        notifyDataChanged();
      })
      .catch((err) => setMessage(errorText(err)));
  };

  const handleClick = () => {
    setMessage(null);
    if (onOpenRecord) {
      deleteOpenRecord();
      return;
    }
    // A delete always asks: the model's own question, else the one of the table's bin icon
    const confirmed = (record = "", removeQuestion = "") => {
      const question = crudQuestion(confirmMessage, record, removeQuestion);
      return !question || window.confirm(question);
    };
    if (targetPath) {
      if (!confirmed()) {
        return;
      }
      runTableAction(tableId, action, true);
      navigate(targetPath);
      return;
    }
    // Asked only once the action can run: no prompt before "Select a row".
    const problem = runTableAction(tableId, action, false, confirmed);
    if (problem) {
      setMessage(entity && action !== "create" ? problem.replace("a row", `a ${entity}`) : problem);
    }
  };

  return (
    <>
      <button id={id} type="button" className={className} style={style} onClick={handleClick}>
        {children || label || `${action.charAt(0).toUpperCase()}${action.slice(1)}${entity ? ` ${entity}` : ""}`}
      </button>
      {message && (
        <span role="alert" style={{ marginLeft: "8px", color: "var(--bsr-danger, #b91c1c)", fontSize: "13px" }}>
          {message}
        </span>
      )}
    </>
  );
};
