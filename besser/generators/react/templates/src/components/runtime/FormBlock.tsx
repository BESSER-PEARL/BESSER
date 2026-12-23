import React, { CSSProperties, createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ApiError, apiRequest } from "../../api/generated/client";
import { notifyDataChanged } from "./dataVersion";
import { FormBlockField, KeptValue, formPayload, initialValues, keptPayload } from "./formData";
import { humanize } from "./humanize";
import { useRecord } from "./recordContext";

export interface FormBlockProps {
  id?: string;
  // The class whose records the form saves; without it the form is only drawn
  endpoint?: string;
  entity?: string;
  fields?: FormBlockField[];
  // "edit" changes the record the page shows, "create" adds one
  mode?: "create" | "edit";
  kept?: KeptValue[];
  // The page to open after saving, else the text to show
  successPath?: string;
  successMessage?: string;
  // The submit button: below the content, unless the content holds a <FormSubmit />
  submitLabel?: string;
  submitId?: string;
  submitClassName?: string;
  appendSubmit?: boolean;
  className?: string;
  style?: CSSProperties;
  // An edit form draws its controls from the values of the record
  children?: React.ReactNode | ((initial: Record<string, any>) => React.ReactNode);
}

const RECORD_TEXTS = {
  none: "Open this page from a record to change it.",
  loading: "Loading...",
  missing: "This record does not exist any more.",
  error: "The record could not be loaded. Please try again.",
};

const errorText = (err: unknown, fields: FormBlockField[]): string => {
  if (err instanceof ApiError && err.status > 0) {
    const data = err.body as any;
    const detail = data?.detail;
    if (Array.isArray(detail)) {
      const label = (name: unknown) =>
        fields.find((field) => field.field === name)?.label ?? humanize(String(name ?? "field"));
      return detail
        .map((e: any) => `${label(e.loc?.[e.loc.length - 1])}: ${e.type === "missing" ? "please fill this in" : e.msg}`)
        .join("; ");
    }
    if (typeof detail === "string") return detail;
    if (detail) return JSON.stringify(detail);
    return data?.message || "Could not save. Please check your input.";
  }
  return "Network error. Please try again.";
};

const SubmitContext = createContext<Partial<FormBlockProps> & { saving: boolean }>({ saving: false });

/** The submit button of the FormBlock around it. */
export const FormSubmit: React.FC = () => {
  const { submitLabel, submitId, submitClassName, saving } = useContext(SubmitContext);
  return (
    <button type="submit" id={submitId} className={submitClassName || "bsr-submit"} disabled={saving}>
      {saving ? "Saving..." : submitLabel}
    </button>
  );
};

/**
 * A GUI form bound to a class: submitting it creates a record (POST to the class endpoint) from the
 * controls bound to the class's attributes, or changes the open record of the page (PUT).
 */
export const FormBlock: React.FC<FormBlockProps> = ({
  id,
  endpoint,
  entity,
  fields = [],
  mode = "create",
  kept = [],
  successPath,
  successMessage,
  submitLabel = "Submit",
  submitId,
  submitClassName,
  appendSubmit = true,
  className,
  style,
  children,
}) => {
  const editing = mode === "edit";
  const navigate = useNavigate();
  const page = useRecord();
  // A page that shows a record of another class has none for this form
  const open = page.cls === entity ? page : { id: undefined, record: null, status: "none" as const };
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);
  // Counts the records added: a new one starts from fresh controls
  const [added, setAdded] = useState(0);
  // The controls start again when the values of the record change (a method changed its status): saving the
  // old ones would undo that. Reading the same values again keeps what the user typed.
  const stored = JSON.stringify(open.record ? initialValues(fields, open.record) : {});
  const initial: Record<string, any> = useMemo(() => JSON.parse(stored), [stored]);

  const controls = editing ? `${open.id} ${stored}` : String(added);
  const formRef = useRef<HTMLFormElement>(null);
  const untouched = useRef(new FormData());
  useEffect(() => {
    if (formRef.current) untouched.current = new FormData(formRef.current);
  }, [controls, open.status]);

  const handleSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    // The dialog of a table or a method button inside the form has a form of its own
    if (event.target !== event.currentTarget) return;
    event.preventDefault();
    if (!endpoint) {
      setStatus({ ok: false, text: "This form is not connected to data yet: nothing was saved." });
      return;
    }
    const data = new FormData(event.currentTarget);
    const update = editing ? { record: open.record, untouched: untouched.current } : undefined;
    const payload = { ...(editing ? keptPayload(kept, open.record) : {}), ...formPayload(fields, data, update) };
    setSaving(true);
    setStatus(null);
    try {
      if (editing) {
        await apiRequest("PUT", `${endpoint}${open.id}/`, { body: payload });
      } else {
        await apiRequest("POST", endpoint, { body: payload });
        setAdded((count) => count + 1);
      }
      notifyDataChanged();
      if (successPath) {
        navigate(successPath);
        return;
      }
      setStatus({ ok: true, text: successMessage || `${entity ? humanize(entity) : "Record"} saved.` });
    } catch (err) {
      console.error("[FormBlock] Error saving:", err);
      setStatus({ ok: false, text: errorText(err, fields) });
    } finally {
      setSaving(false);
    }
  };

  // Enter in the search of a table or in a chat inside the form does not save the form
  const handleKeyPress = (event: React.KeyboardEvent<HTMLFormElement>) => {
    const target = event.target;
    if (event.key === "Enter" && target instanceof HTMLInputElement && target.form === event.currentTarget
      && target.closest(".bsr-runtime")) {
      event.preventDefault();
    }
  };

  if (editing && open.status !== "ready") {
    return (
      <div id={id} className={className} style={style} role="status">
        {RECORD_TEXTS[open.status]}
      </div>
    );
  }

  return (
    <SubmitContext.Provider value={{ submitLabel, submitId, submitClassName, saving }}>
      <form id={id} className={className} style={style} ref={formRef} onSubmit={handleSubmit} onKeyPress={handleKeyPress}>
        <React.Fragment key={controls}>
          {typeof children === "function" ? children(initial) : children}
        </React.Fragment>
        {appendSubmit && <FormSubmit />}
        {status && (
          <div
            role={status.ok ? "status" : "alert"}
            style={{
              marginTop: "10px",
              padding: "8px 12px",
              borderRadius: "6px",
              fontSize: "14px",
              background: status.ok ? "#dcfce7" : "#fee2e2",
              color: status.ok ? "#166534" : "#991b1b",
            }}
          >
            {status.text}
          </div>
        )}
      </form>
    </SubmitContext.Provider>
  );
};
