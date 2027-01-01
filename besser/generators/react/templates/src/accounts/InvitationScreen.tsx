import React from "react";
import { NewPasswordForm, Problem, useRequest } from "./AccountForm";
import { Screen, useAnswer } from "./AccountGate";
import { accountsApi } from "./accountsApi";
import { forgetInvitation } from "./links";

/** For whoever opened the link an administrator gave them: to choose a password, which also signs them in. */
export const InvitationScreen: React.FC<{ token: string }> = ({ token }) => {
  const { answer: username, problem: refused, silent, retry } = useAnswer(() => accountsApi.invited(token), token);
  const { busy, problem, setProblem, run } = useRequest();
  const accept = async ({ password }: Record<string, string>) => {
    if (await run(() => accountsApi.accept(token, password))) forgetInvitation();
  };
  if (username) {
    return (
      <Screen title="Choose your password">
        <p>Your user name is <strong>{username}</strong>. You sign in with it and this password from now on.</p>
        <NewPasswordForm username={username} submitLabel="Save and sign in" busy={busy} problem={problem}
          setProblem={setProblem} onPassword={accept} />
      </Screen>
    );
  }
  if (silent) return <Screen><p>This page opens as soon as the app's API answers.</p></Screen>;
  if (!refused) return <Screen><p role="status" className="accounts-loading">Loading...</p></Screen>;
  return (
    <Screen title="This link does not work">
      <Problem text={refused} />
      <div className="accounts-actions">
        <button type="button" className="bsr-submit" onClick={forgetInvitation}>Go to the app</button>
        <button type="button" className="accounts-button" onClick={retry}>Try again</button>
      </div>
    </Screen>
  );
};
