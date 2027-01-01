import React, { InputHTMLAttributes, useEffect, useId, useRef, useState } from "react";
import { ApiError } from "../api/generated/client";
import { errorText } from "../components/runtime/errorText";
import { accountsApi } from "./accountsApi";
import { setupCode } from "./links";

const LABELS = {
  username: "User name",
  password: "Password",
  current_password: "Current password",
  new_password: "New password",
  setup_code: "Setup code",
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
  const [shown, setShown] = useState(false);
  const [capsLock, setCapsLock] = useState(false);
  const isPassword = input.type === "password";
  const field = (
    <input {...input} type={shown ? "text" : input.type} id={id} className="bsr-control" required
      aria-describedby={hint && `${id}-hint`} {...(isPassword && { autoCapitalize: "none", autoCorrect: "off", spellCheck: false,
        onKeyUp: (event: React.KeyboardEvent) => setCapsLock(event.getModifierState("CapsLock")), onBlur: () => setCapsLock(false) })} />
  );
  return (
    <div className="bsr-field">
      <label className="bsr-label" htmlFor={id}>{label}</label>
      {isPassword ? (
        <div className="accounts-password">
          {field}
          <button type="button" className="accounts-button" aria-pressed={shown} aria-label={`Show ${label.toLowerCase()}`}
            onClick={() => setShown(!shown)}>{shown ? "Hide" : "Show"}</button>
        </div>
      ) : field}
      {capsLock && <p role="status" className="accounts-hint">Caps Lock is on.</p>}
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

/** To choose a password: the person types it twice. `username` tells a password manager whose it is. */
export const NewPasswordForm: React.FC<Omit<AccountFormProps, "children" | "onSubmit"> & {
  username: string; label?: string; setProblem: (text: string) => void; onPassword: (values: Record<string, string>) => void;
  children?: React.ReactNode;
}> = ({ username, label, setProblem, onPassword, children, ...form }) => (
  <AccountForm {...form} onSubmit={(values) => (isRepeated(values) ? onPassword(values) : setProblem(NOT_REPEATED))}>
    <input type="text" name="username" autoComplete="username" value={username} readOnly hidden />
    {children}
    <NewPasswordField label={label} />
    <RepeatField />
  </AccountForm>
);

/** To make the first account, with the setup code of the link that was opened, else the one the person types. */
export const FirstAccount: React.FC<{ autoFocus?: boolean; onRefused: () => void }> = ({ autoFocus, onRefused }) => {
  const { busy, problem, setProblem, run } = useRequest();
  const [code, setCode] = useState(setupCode);
  const signUp = async (values: Record<string, string>) => {
    if (!isRepeated(values)) {
      setProblem(NOT_REPEATED);
      return;
    }
    const done = await run(async () => {
      try {
        await accountsApi.signUp(values.username, values.password, code || values.setup_code);
      } catch (err) {
        if (err instanceof ApiError && err.status === 403) setCode(""); // it can be of an earlier start of the app
        throw err;
      }
    });
    if (done) return;
    // Somebody else may have made the first account: ask again whether it is still to be made
    onRefused();
  };
  return (
    <>
      <p>This account is the administrator: it can add the accounts of other people.</p>
      <AccountForm submitLabel="Create account" busy={busy} problem={problem} onSubmit={signUp}>
        {!code && (
          <Field label={LABELS.setup_code} name="setup_code" autoComplete="off" autoCapitalize="characters" spellCheck={false}
            maxLength={128} defaultValue={setupCode} autoFocus={autoFocus}
            hint="It shows that the app is yours. You find it where the app was started: in that window, or in the log of the backend." />
        )}
        <UserNameField isNew autoFocus={autoFocus && Boolean(code)} />
        <NewPasswordField />
        <RepeatField />
      </AccountForm>
    </>
  );
};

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
