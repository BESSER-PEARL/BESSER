import React, { CSSProperties, useState } from "react";
import { useNavigate } from "react-router-dom";
import { TableActionName, useTableContext } from "../../contexts/TableContext";

export interface CrudButtonProps {
  id?: string;
  label?: string;
  /** Shown instead of the label, such as an icon. */
  children?: React.ReactNode;
  action: TableActionName;
  // The table bound to the entity: its dialog, endpoint and selected row are used
  tableId: string;
  entity?: string;
  // Route of the table's page when it is not on this one (create only)
  targetPath?: string;
  confirmMessage?: string;
  className?: string;
  style?: CSSProperties;
}

/**
 * Create / update / delete button of a GUI model. It drives the bound table:
 * create opens the table's Add dialog, update opens its Edit dialog on the
 * selected row, delete removes the selected row - the same requests the
 * table's own controls send.
 */
export const CrudButton: React.FC<CrudButtonProps> = ({
  id,
  label,
  children,
  action,
  tableId,
  entity,
  targetPath,
  confirmMessage,
  className,
  style,
}) => {
  const { runTableAction } = useTableContext();
  const navigate = useNavigate();
  const [message, setMessage] = useState<string | null>(null);

  const handleClick = () => {
    setMessage(null);
    // The model's own question; for a delete, with the record it is about: Customer "Ada Lovelace"
    const confirmed = (record = "") => {
      if (!confirmMessage) return true;
      const about = action === "delete" && record ? `\n\n${record.charAt(0).toUpperCase()}${record.slice(1)}` : "";
      return window.confirm(confirmMessage + about);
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
