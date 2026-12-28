import React, { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { ApiError } from "../api/generated/client";
import { AccountForm, Field, NOT_REPEATED, NewPasswordField, Problem, RepeatField, UserNameField, isRepeated, useRequest } from "./AccountForm";
import { Account, Role, accountsApi } from "./accountsApi";

/** The browser's own modal dialog: it keeps the focus inside, and gives it back to what had it before. */
const Dialog: React.FC<{ title: string; onClose: () => void; children: React.ReactNode }> = ({ title, onClose, children }) => {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    element.querySelector<HTMLElement>("input:not([hidden])")?.focus();
    return () => element.close();
  }, []);

  return (
    <dialog
      ref={dialog}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="bsr-runtime accounts-dialog"
      onCancel={(event) => {
        event.preventDefault(); // Escape: closed by leaving it out of the page
        onClose();
      }}
    >
      <header>
        <h2 id={titleId}>{title}</h2>
        <button type="button" className="accounts-button" onClick={onClose}>Close</button>
      </header>
      {children}
    </dialog>
  );
};

export const ChangePassword: React.FC<{ account: Account; onClose: () => void }> = ({ account, onClose }) => {
  const { busy, problem, setProblem, run } = useRequest();
  const [changed, setChanged] = useState(false);

  const change = async (values: Record<string, string>) => {
    if (!isRepeated(values)) {
      setProblem(NOT_REPEATED);
      return;
    }
    const done = await run(async () => {
      try {
        await accountsApi.changePassword(values.current, values.password);
      } catch (err) {
        // The current password is wrong, or the session has ended: where it has, this ends it here, too
        if (err instanceof ApiError && err.status === 401) await accountsApi.own();
        throw err;
      }
      // The API ends the sessions of an account whose password changes: go on with a new one
      await accountsApi.signIn(account.username, values.password);
    });
    if (done) setChanged(true);
  };

  return (
    <Dialog title="Change password" onClose={onClose}>
      {changed ? <p role="status">Your password is changed.</p> : (
        <AccountForm submitLabel="Change password" busy={busy} problem={problem} onSubmit={change}>
          {/* Tells a password manager whose password it is */}
          <input type="text" name="username" autoComplete="username" value={account.username} readOnly hidden />
          <Field label="Current password" name="current" type="password" autoComplete="current-password" maxLength={128} />
          <NewPasswordField label="New password" />
          <RepeatField />
        </AccountForm>
      )}
    </Dialog>
  );
};

const RoleOptions: React.FC = () => (
  <>
    <option value="member">Member</option>
    <option value="administrator">Administrator</option>
  </>
);

/** For an administrator: the accounts of the app. */
export const ManageAccounts: React.FC<{ own: Account; onOwnChanged: () => void; onClose: () => void }> = ({ own, onOwnChanged, onClose }) => {
  const { busy, problem, run } = useRequest();
  const [accounts, setAccounts] = useState<Account[]>();
  // The form that is open: to add an account, or for a new password of the account with this id
  const [form, setForm] = useState<"add" | number | null>(null);
  const [done, setDone] = useState("");
  const roleId = useId();

  const load = async () => setAccounts(await accountsApi.list());
  useEffect(() => {
    run(load);
  }, []);

  const open = (next: "add" | number | null) => {
    setDone("");
    setForm(next);
  };

  /** Makes a change, then shows the accounts as they are now. */
  const change = async (request: () => Promise<unknown>, said: string) => {
    setDone("");
    const succeeded = await run(async () => {
      await request();
      await load();
    });
    if (succeeded) {
      setForm(null);
      setDone(said);
    }
  };

  /** A change of one's own account can take away the right to manage accounts, or the account itself. */
  const changeOwn = async (warning: string, request: () => Promise<unknown>) => {
    if (window.confirm(warning) && await run(request)) {
      onOwnChanged();
      onClose();
    }
  };

  const changeRole = (account: Account, role: Role) => {
    open(null);
    const request = () => accountsApi.change(account.id, { role });
    if (account.id === own.id) changeOwn("You will no longer be able to manage accounts. Continue?", request);
    else change(request, `${account.username} is now ${role === "administrator" ? "an administrator" : "a member"}.`);
  };

  const remove = (account: Account) => {
    open(null);
    const request = () => accountsApi.remove(account.id);
    if (account.id === own.id) changeOwn("Remove your own account? You will not be able to sign in with it any more.", request);
    else if (window.confirm(`Remove the account ${account.username}? This person will not be able to sign in any more.`)) {
      change(request, `The account ${account.username} is removed.`);
    }
  };

  if (!accounts) {
    return (
      <Dialog title="Accounts" onClose={onClose}>
        {problem ? (
          <>
            <Problem text={problem} />
            <button type="button" className="bsr-submit" onClick={() => run(load)}>Try again</button>
          </>
        ) : <p role="status">Loading...</p>}
      </Dialog>
    );
  }

  return (
    <Dialog title="Accounts" onClose={onClose}>
      {form === null && <Problem text={problem} />}
      <p role="status" className="accounts-done">{done}</p>
      <ul className="accounts-list">
        {accounts.map((account) => (
          <li key={account.id}>
            <span className="accounts-who">{account.username}{account.id === own.id && " (you)"}</span>
            <select className="bsr-control" aria-label={`Role of ${account.username}`} value={account.role} disabled={busy}
              onChange={(event) => changeRole(account, event.target.value as Role)}>
              <RoleOptions />
            </select>
            {account.id !== own.id && (
              <button type="button" className="accounts-button" aria-label={`New password for ${account.username}`}
                aria-expanded={form === account.id} disabled={busy} onClick={() => open(form === account.id ? null : account.id)}>
                New password
              </button>
            )}
            <button type="button" className="accounts-button" aria-label={`Remove ${account.username}`} disabled={busy}
              onClick={() => remove(account)}>
              Remove
            </button>
            {form === account.id && (
              <AccountForm submitLabel="Set password" busy={busy} problem={problem} onCancel={() => open(null)}
                onSubmit={({ password }) => change(() => accountsApi.change(account.id, { password }),
                  `${account.username} has a new password.`)}>
                <NewPasswordField label={`New password for ${account.username}`} autoFocus />
              </AccountForm>
            )}
          </li>
        ))}
      </ul>
      {form === "add" ? (
        <section>
          <h3>Add an account</h3>
          <AccountForm submitLabel="Add account" busy={busy} problem={problem} onCancel={() => open(null)}
            onSubmit={({ username, password, role }) => change(() => accountsApi.add(username, password, role as Role),
              `The account ${username} is added.`)}>
            <UserNameField isNew autoFocus />
            <NewPasswordField label="First password" />
            <div className="bsr-field">
              <label className="bsr-label" htmlFor={roleId}>Role</label>
              <select id={roleId} name="role" className="bsr-control">
                <RoleOptions />
              </select>
            </div>
          </AccountForm>
        </section>
      ) : <button type="button" className="bsr-submit" disabled={busy} onClick={() => open("add")}>Add account</button>}
    </Dialog>
  );
};
