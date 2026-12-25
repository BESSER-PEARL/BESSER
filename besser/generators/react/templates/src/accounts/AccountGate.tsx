import React, { useEffect, useState, useSyncExternalStore } from "react";
import { askApi, useApiSilent } from "../components/runtime/apiStatus";
import { errorText } from "../components/runtime/errorText";
import { AccountBar } from "./AccountBar";
import { AccountForm, Field, NOT_REPEATED, NewPasswordField, Problem, RepeatField, UserNameField, isRepeated, useRequest } from "./AccountForm";
import { accountsApi } from "./accountsApi";
import { getToken, subscribe, wasRefused } from "./session";
import "./accounts.css";

/** What `ask` answers for `subject`. It is asked again by `retry`, and when an API that was silent answers again. */
const useAnswer = <T,>(ask: () => Promise<T>, subject: string) => {
  const silent = useApiSilent();
  const [answer, setAnswer] = useState<T>();
  const [problem, setProblem] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (silent) return undefined;
    let current = true;
    setProblem("");
    ask().then(
      (value) => { if (current) setAnswer(value); },
      async (err) => {
        if (!err?.status) await askApi(); // a silent API is the notice's to tell (ApiNotice)
        if (current) setProblem(errorText(err));
      },
    );
    return () => {
      current = false;
    };
  }, [silent, attempt, subject]);

  return { answer, problem, silent, retry: () => setAttempt((count) => count + 1) };
};

/** A screen instead of the app. */
const Screen: React.FC<{ title?: string; children: React.ReactNode }> = ({ title, children }) => (
  <main className="bsr-runtime accounts-screen">
    <div className="accounts-card">
      <p className="accounts-app">{document.title}</p>
      {title && <h1>{title}</h1>}
      {children}
    </div>
  </main>
);

const Waiting: React.FC<{ problem: string; silent: boolean; retry: () => void }> = ({ problem, silent, retry }) => (
  <Screen>
    {silent ? <p>This page opens as soon as the app's API answers.</p>
      : problem ? (
        <>
          <Problem text={problem} />
          <button type="button" className="bsr-submit" onClick={retry}>Try again</button>
        </>
      ) : <p role="status" className="accounts-loading">Loading...</p>}
  </Screen>
);

const SignedOut: React.FC = () => {
  const { answer: signUpOpen, retry, ...waiting } = useAnswer(accountsApi.isSignUpOpen, "");
  const { busy, problem, setProblem, run } = useRequest();
  if (signUpOpen === undefined) return <Waiting {...waiting} retry={retry} />;

  const signIn = (values: Record<string, string>) => run(() => accountsApi.signIn(values.username, values.password));
  const signUp = async (values: Record<string, string>) => {
    if (!isRepeated(values)) {
      setProblem(NOT_REPEATED);
      return;
    }
    // Where it is refused, somebody else may have made the first account: ask again whether it is still to be made
    if (!(await run(() => accountsApi.signUp(values.username, values.password)))) retry();
  };

  return signUpOpen ? (
    <Screen key="first" title="Create the first account">
      <p>This account is the administrator: it can add the accounts of other people.</p>
      <AccountForm submitLabel="Create account" busy={busy} problem={problem} onSubmit={signUp}>
        <UserNameField isNew autoFocus />
        <NewPasswordField />
        <RepeatField />
      </AccountForm>
    </Screen>
  ) : (
    <Screen key="sign-in" title="Sign in">
      {wasRefused() && <p role="status">Your session has ended. Sign in to continue.</p>}
      <AccountForm submitLabel="Sign in" busy={busy} problem={problem} onSubmit={signIn}>
        <UserNameField autoFocus />
        <Field label="Password" name="password" type="password" autoComplete="current-password" maxLength={128} />
      </AccountForm>
    </Screen>
  );
};

const SignedIn: React.FC<{ token: string; children: React.ReactNode }> = ({ token, children }) => {
  // With another token (a new password, another tab) the account is asked again while the app stays as it is
  const { answer: account, retry, ...waiting } = useAnswer(accountsApi.own, token);
  if (!account) return <Waiting {...waiting} retry={retry} />;
  return (
    <>
      <AccountBar account={account} onChanged={retry} />
      {children}
    </>
  );
};

/**
 * Shows the app to a person who is signed in, and to anybody else the screen to sign in, or to create the first
 * account. The address stays the same, so after signing in again a person is where they were.
 */
export const AccountGate: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const token = useSyncExternalStore(subscribe, getToken);
  return token ? <SignedIn token={token}>{children}</SignedIn> : <SignedOut />;
};
