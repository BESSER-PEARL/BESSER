import React, { InputHTMLAttributes, useEffect, useId, useRef, useState } from "react";
import { errorText } from "../components/runtime/errorText";

const LABELS = {
  username: "User name",
  password: "Password",
  current_password: "Current password",
  new_password: "New password",
};

/** Runs one request at a time: whether one is running, and what was wrong with the last one. */
export const useRequest = () => {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  // A button loses the focus while it is disabled: it gets it back
  const focused = useRef<Element | null>(null);
  useEffect(() => {
    if (!busy && document.activeElement === document.body) (focused.current as HTMLElement | null)?.focus();
  }, [busy]);

  /** True when the request succeeded. */
  const run = async (request: () => Promise<unknown>): Promise<boolean> => {
    focused.current = document.activeElement;
    setBusy(true);
    setProblem("");
    try {
      await request();
      return true;
    } catch (err) {
      setProblem(errorText(err, LABELS)); // not in the console: the answer to an invalid password can hold it
      return false;
    } finally {
      setBusy(false);
    }
  };
  return { busy, problem, setProblem, run };
};

export const Problem: React.FC<{ text: string }> = ({ text }) => {
  const box = useRef<HTMLDivElement>(null);
  // Below a long form in a dialog on a phone it would be out of sight
  // In braces: scrollIntoView answers a promise in recent browsers, and an effect may only return its clean-up
  useEffect(() => {
    box.current?.scrollIntoView({ block: "nearest" });
  }, [text]);
  return text ? <div ref={box} role="alert" className="accounts-problem">{text}</div> : null;
};

type FieldProps = InputHTMLAttributes<HTMLInputElement> & { label: string; name: string; hint?: string };

export const Field: React.FC<FieldProps> = ({ label, hint, ...input }) => {
  const id = useId();
  return (
    <div className="bsr-field">
      <label className="bsr-label" htmlFor={id}>{label}</label>
      <input {...input} id={id} className="bsr-control" required aria-describedby={hint && `${id}-hint`} />
      {hint && <p id={`${id}-hint`} className="accounts-hint">{hint}</p>}
    </div>
  );
};

/** The name of a new account (`isNew`), or of the one to sign in with. */
export const UserNameField: React.FC<{ isNew?: boolean; autoFocus?: boolean }> = ({ isNew, autoFocus }) => (
  <Field label={LABELS.username} name="username" autoCapitalize="none" spellCheck={false} autoFocus={autoFocus}
    autoComplete="username" minLength={isNew ? 3 : undefined} maxLength={254}
    hint={isNew ? "At least 3 characters, without spaces." : undefined} />
);

export const NewPasswordField: React.FC<{ label?: string; autoFocus?: boolean }> = ({ label = LABELS.password, autoFocus }) => (
  <Field label={label} name="password" type="password" autoComplete="new-password" minLength={8} maxLength={128}
    autoFocus={autoFocus} hint="At least 8 characters." />
);

/** For a new password typed twice: `isRepeated` says whether both are the same. */
export const RepeatField: React.FC = () => (
  <Field label="Repeat password" name="repeated" type="password" autoComplete="new-password" maxLength={128} />
);
export const NOT_REPEATED = "The two passwords are not the same.";
export const isRepeated = (values: Record<string, string>): boolean => values.password === values.repeated;

interface AccountFormProps {
  submitLabel: string;
  busy: boolean;
  problem: string;
  onSubmit: (values: Record<string, string>) => void;
  onCancel?: () => void;
  children: React.ReactNode;
}

/** The values are by the name of the field; the user name is without the space a phone's keyboard adds to it. */
export const AccountForm: React.FC<AccountFormProps> = ({ submitLabel, busy, problem, onSubmit, onCancel, children }) => {
  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busy) return;
    const values: Record<string, string> = {};
    new FormData(event.currentTarget).forEach((value, name) => {
      values[name] = name === "username" ? String(value).trim() : String(value);
    });
    onSubmit(values);
  };
  return (
    <form onSubmit={handleSubmit}>
      {children}
      <Problem text={problem} />
      <div className="accounts-actions">
        <button type="submit" className="bsr-submit" disabled={busy}>{busy ? "Please wait..." : submitLabel}</button>
        {onCancel && <button type="button" className="accounts-button" disabled={busy} onClick={onCancel}>Cancel</button>}
      </div>
    </form>
  );
};
