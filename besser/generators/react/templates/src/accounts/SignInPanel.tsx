import React, { useContext, useState } from "react";
import { createPortal } from "react-dom";
import { Link, useHref, useLocation } from "react-router-dom";
import { NEXT_PAGE, SignedInAccount, useAnswer } from "./AccountGate";
import { AccountForm, Field, NOT_REPEATED, NewPasswordField, Problem, RepeatField, UserNameField, isRepeated, useRequest } from "./AccountForm";
import { accountsApi } from "./accountsApi";
import { OfferedProvider, forgetProblem, offeredProviders, signInWith, useReturn } from "./providers";
import { wasRefused } from "./session";
import "./signIn.css";

interface SignInPanelProps {
  id?: string;
  className?: string;
  title?: string;
  /** The ids of the providers to choose from. One the backend is not set up for has no button. */
  providers?: string[];
  /** Whether the user name and the password are asked for right away, not after a button. */
  password?: boolean;
}

/** The marks the two companies ask for on such a button. */
const MARKS: Record<string, React.ReactNode> = {
  google: (
    <svg viewBox="0 0 48 48" width="20" height="20" aria-hidden="true">
      <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z" />
      <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z" />
      <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z" />
      <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z" />
    </svg>
  ),
  microsoft: (
    <svg viewBox="0 0 21 21" width="20" height="20" aria-hidden="true">
      <path fill="#F25022" d="M1 1h9v9H1z" />
      <path fill="#7FBA00" d="M11 1h9v9h-9z" />
      <path fill="#00A4EF" d="M1 11h9v9H1z" />
      <path fill="#FFB900" d="M11 11h9v9h-9z" />
    </svg>
  ),
};

const FirstAccount: React.FC<{ onRefused: () => void }> = ({ onRefused }) => {
  const { busy, problem, setProblem, run } = useRequest();
  const signUp = async (values: Record<string, string>) => {
    if (!isRepeated(values)) {
      setProblem(NOT_REPEATED);
      return;
    }
    // Where it is refused, somebody else may have made the first account: ask again whether it is still to be made
    if (!(await run(() => accountsApi.signUp(values.username, values.password)))) onRefused();
  };
  return (
    <>
      <h2>Create the first account</h2>
      <p>This account is the administrator: it can add the accounts of other people.</p>
      <AccountForm submitLabel="Create account" busy={busy} problem={problem} onSubmit={signUp}>
        <UserNameField isNew />
        <NewPasswordField />
        <RepeatField />
      </AccountForm>
    </>
  );
};

const PasswordForm: React.FC<{ autoFocus: boolean }> = ({ autoFocus }) => {
  const { busy, problem, run } = useRequest();
  const signIn = ({ username, password }: Record<string, string>) => {
    forgetProblem();
    run(() => accountsApi.signIn(username, password));
  };
  return (
    <AccountForm submitLabel="Sign in" busy={busy} problem={problem} onSubmit={signIn}>
      <UserNameField autoFocus={autoFocus} />
      <Field label="Password" name="password" type="password" autoComplete="current-password" maxLength={128} />
    </AccountForm>
  );
};

const SignIn: React.FC<{ title?: string; offered: OfferedProvider[]; password: boolean }> = ({ title, offered, password }) => {
  const { problem } = useReturn();
  const location = useLocation();
  // Where the gate says the person wanted to go, else this page
  const wanted = (location.state as { signInFor?: string } | null)?.signInFor ?? (location.pathname + location.search).replace(/^\/+/, "/");
  const address = useHref(wanted);
  const [opened, setOpened] = useState(false);
  const withPassword = password || opened || !offered.length;
  return (
    <>
      {title && <h2>{title}</h2>}
      {wasRefused() && !problem && <p role="status">Your session has ended. Sign in to continue.</p>}
      <Problem text={problem} />
      {offered.length > 0 && (
        <div className="accounts-providers">
          {offered.map((provider) => (
            <button key={provider.id} type="button" className="accounts-button" onClick={() => signInWith(provider, address)}>
              {MARKS[provider.id]}
              Continue with {provider.label}
            </button>
          ))}
          {withPassword ? <p className="accounts-or">or</p> : (
            <button type="button" className="accounts-other" onClick={() => setOpened(true)}>Sign in with a user name</button>
          )}
        </div>
      )}
      {withPassword && <PasswordForm autoFocus={opened} />}
    </>
  );
};

const SignedOut: React.FC<Omit<SignInPanelProps, "id" | "className">> = ({ title, providers = [], password = true }) => {
  const { answer, problem, silent, retry } = useAnswer(async () => {
    const [signUpOpen, offered] = await Promise.all([accountsApi.isSignUpOpen(), providers.length ? offeredProviders() : []]);
    return { signUpOpen, offered };
  }, "");
  if (answer?.signUpOpen) return <FirstAccount onRefused={retry} />;
  if (answer) {
    const offered = providers.flatMap((id) => answer.offered.filter((provider) => provider.id === id));
    return <SignIn title={title} offered={offered} password={password} />;
  }
  if (silent) return <p>You can sign in as soon as the app's API answers.</p>;
  return problem ? (
    <>
      <Problem text={problem} />
      <button type="button" className="bsr-submit" onClick={retry}>Try again</button>
    </>
  ) : <p role="status" className="accounts-loading">Loading...</p>;
};

/**
 * Lets the forms of the panel stand inside a form of the page. A browser keeps the submit of an inner form from what is
 * around the outer one, where React listens: it would send the inner form itself, with the password in the address.
 * React listens at the place of a portal too, and that is inside the outer form.
 */
const OwnForms: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [place, setPlace] = useState<HTMLDivElement | null>(null);
  return <div ref={setPlace}>{place && createPortal(children, place)}</div>;
};

/** Where people sign in, on a page of the app; to whoever is signed in it says so. */
export const SignInPanel: React.FC<SignInPanelProps> = ({ id, className = "", ...shown }) => {
  const account = useContext(SignedInAccount);
  return (
    <section id={id} className={`bsr-runtime accounts-panel ${className}`.trim()} aria-label={shown.title || "Sign in"}>
      {account ? (
        <>
          <p>You are signed in as <strong>{account.username}</strong>.</p>
          <div className="accounts-actions">
            {NEXT_PAGE && <Link className="bsr-submit" to={NEXT_PAGE.path}>Go to {NEXT_PAGE.name}</Link>}
            <button type="button" className="accounts-button" onClick={accountsApi.signOut}>Sign out</button>
          </div>
        </>
      ) : <OwnForms><SignedOut {...shown} /></OwnForms>}
    </section>
  );
};
