import React, { CSSProperties, createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiRequest } from "../../api/generated/client";
import { unansweredSave } from "./apiStatus";
import { notifyDataChanged } from "./dataVersion";
import { errorText } from "./errorText";
import { FormBlockField, KeptValue, formPayload, initialValues, keptPayload, lacksLink } from "./formData";
import { humanize } from "./humanize";
import { useRecord } from "./recordContext";
import { recordPath, savedRecord } from "./recordPath";

export interface FormBlockProps {
  id?: string;
  // The class whose records the form saves; without it the form is only drawn
  endpoint?: string;
  entity?: string;
  fields?: FormBlockField[];
  // "edit" changes the record the page shows, "create" adds one
  mode?: "create" | "edit";
  kept?: KeptValue[];
  // The page shows a record of this subclass of the form's class: its key and query as one of the form's class
  openAs?: { cls: string; keyFields: string[]; query?: string };
  // The mandatory links without a field in the form, and the class each leads to
  linksToAdd?: Array<{ field: string; entity: string }>;
  // The page to open after saving, else the text to show
  successPath?: string;
  // That page shows one record: the one just saved, whose key is in `keyFields`, or the one open here
  successRecord?: "saved" | "open";
  keyFields?: string[];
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
  several: "Several records have this address. Open the record from its list again.",
  error: "The record could not be loaded. Please try again.",
};

// What the record needs and is saved without: a link its field left out (`later`), and those `elsewhere`
const stillToAdd = (fields: FormBlockField[], payload: Record<string, any>, elsewhere: string[] = []): string => {
  const left = fields.filter(({ field, later }) => later && [payload[field] ?? ""].flat().every((value) => value === ""))
    .map(({ later }) => later);
  const missing = Array.from(new Set([...left, ...elsewhere]));
  return missing.length > 0 ? `Still to add: ${missing.join(", ")}.` : "";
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
  openAs,
  linksToAdd = [],
  successPath,
  successRecord,
  keyFields,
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
  // A page that shows a record of another class has none for this form; one of a subclass is one of this class too
  const open = page.cls === entity ? page
    : openAs && page.cls === openAs.cls ? { ...page, id: recordPath(page.record, openAs.keyFields), query: openAs.query ?? "" }
    : { id: undefined, query: "", record: null, status: "none" as const };
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);
  // Counts the records added: a new one starts from fresh controls
  const [added, setAdded] = useState(0);
  // The controls start again when the values of the record change (a method changed its status): saving the
  // old ones would undo that. Reading the same values again keeps what the user typed.
  const stored = JSON.stringify(open.record ? initialValues(fields, open.record) : {});
  const initial: Record<string, any> = useMemo(() => JSON.parse(stored), [stored]);

  // One without a field is known to be missing on a new record, and on a saved one that shows it
  const elsewhere = linksToAdd.filter(({ field }) => !editing || lacksLink(open.record, field))
    .map(({ field, entity: other }) => humanize(other === entity ? field : other).toLowerCase());

  const controls = editing ? `${open.id}${open.query} ${stored}` : String(added);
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
      let saved: any;
      if (editing) {
        await apiRequest("PUT", `${endpoint}${open.id}/${open.query}`, { body: payload });
      } else {
        const answer = await apiRequest("POST", endpoint, { body: payload });
        saved = savedRecord(answer, entity);
        setAdded((count) => count + 1);
      }
      notifyDataChanged();
      const text = successMessage || `${entity ? humanize(entity) : "Record"} saved.`;
      setStatus({ ok: true, text: `${text} ${stillToAdd(fields, payload, elsewhere)}`.trim() });
      if (successPath) {
        const record = successRecord === "saved" ? `/${recordPath(saved, keyFields)}`
          : successRecord === "open" ? `/${page.id}${page.query ?? ""}` : "";
        navigate(successPath + record);
      }
    } catch (err) {
      console.error("[FormBlock] Error saving:", err);
      const labels = Object.fromEntries(fields.map(({ field, label }) => [field, label]));
      setStatus({ ok: false, text: (await unansweredSave(err)) ?? errorText(err, labels) });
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
        {editing && !status && elsewhere.length > 0 && (
          <div style={{ margin: "10px 0", fontSize: "14px" }}>{stillToAdd([], {}, elsewhere)}</div>
        )}
        {appendSubmit && <FormSubmit />}
        {status && (
          <div
            role={status.ok ? "status" : "alert"}
            style={{
              marginTop: "10px",
              padding: "8px 12px",
              borderRadius: "6px",
              fontSize: "14px",
              background: status.ok ? "var(--bsr-ok-surface, #dcfce7)" : "var(--bsr-danger-surface, #fee2e2)",
              color: status.ok ? "var(--bsr-ok, #166534)" : "var(--bsr-danger, #991b1b)",
            }}
          >
            {status.text}
          </div>
        )}
      </form>
    </SubmitContext.Provider>
  );
};
