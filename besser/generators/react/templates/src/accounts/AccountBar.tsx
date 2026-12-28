import React, { useEffect, useRef, useState } from "react";
import { ChangePassword, ManageAccounts } from "./AccountDialogs";
import { Account, accountsApi } from "./accountsApi";

type Dialog = "password" | "accounts";

/** Above the app: who is signed in, and what they can do with their account. */
export const AccountBar: React.FC<{ account: Account; onChanged: () => void }> = ({ account, onChanged }) => {
  const [open, setOpen] = useState(false);
  const [dialog, setDialog] = useState<Dialog | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return undefined;
    menu.current?.querySelector<HTMLElement>("button")?.focus();
    const closeOutside = (event: PointerEvent) => {
      const target = event.target as Node;
      if (!menu.current?.contains(target) && !button.current?.contains(target)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOutside);
    return () => document.removeEventListener("pointerdown", closeOutside);
  }, [open]);

  const close = () => {
    setOpen(false);
    button.current?.focus();
  };

  // The button has the focus when a dialog opens, so it gets it back when the dialog closes
  const show = (next: Dialog) => {
    close();
    setDialog(next);
  };

  const handleMenuKey = (event: React.KeyboardEvent) => {
    const items = Array.from(menu.current?.querySelectorAll<HTMLElement>("button") ?? []);
    const at = items.indexOf(document.activeElement as HTMLElement);
    const moves: Record<string, number> = {
      ArrowDown: (at + 1) % items.length,
      ArrowUp: (at - 1 + items.length) % items.length,
      Home: 0,
      End: items.length - 1,
    };
    if (event.key in moves) {
      event.preventDefault();
      items[moves[event.key]].focus();
    } else if (event.key === "Escape") {
      close();
    } else if (event.key === "Tab") {
      close(); // the focus goes on from the button
    }
  };

  const item = (text: string, onClick: () => void) => (
    <button type="button" role="menuitem" tabIndex={-1} onClick={onClick}>{text}</button>
  );

  return (
    <div className="bsr-runtime accounts-bar">
      <button
        ref={button}
        type="button"
        className="accounts-name"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`Account: ${account.username}`}
        onClick={() => setOpen(!open)}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown") {
            event.preventDefault();
            setOpen(true);
          }
        }}
      >
        <span>{account.username}</span>
        <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M6 9l6 6 6-6" />
        </svg>
      </button>
      {open && (
        <div ref={menu} role="menu" aria-label="Account" className="accounts-menu" onKeyDown={handleMenuKey}>
          {item("Change password", () => show("password"))}
          {account.role === "administrator" && item("Manage accounts", () => show("accounts"))}
          {item("Sign out", () => {
            close();
            accountsApi.signOut();
          })}
        </div>
      )}
      {dialog === "password" && <ChangePassword account={account} onClose={() => setDialog(null)} />}
      {dialog === "accounts" && <ManageAccounts own={account} onOwnChanged={onChanged} onClose={() => setDialog(null)} />}
    </div>
  );
};
