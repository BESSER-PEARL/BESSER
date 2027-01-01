// What a link to this app can carry after the #, where no server sees it: the code to make the first account with (the
// one start.py opens), or the token with which a person who was invited chooses a password.
const [, kind, written = ""] = /^#(setup|invite)=(.*)$/.exec(window.location.hash) ?? [];
const decoded = (text: string): string => {
  try {
    return decodeURIComponent(text);
  } catch {
    return text; // a code with a % that somebody wrote into the address by hand
  }
};
const value = decoded(written);
// Out of the address before the app reads it: it is not to be in the history or in a bookmark
if (kind) window.history.replaceState(null, "", window.location.pathname + window.location.search);

// A link that is pasted into a window with this app open changes only what is after the #
window.addEventListener("hashchange", () => {
  if (/^#(setup|invite)=/.test(window.location.hash)) window.location.reload();
});

export const setupCode = kind === "setup" ? value : "";

let invitation = kind === "invite" && value ? value : null;
const listeners = new Set<() => void>();

/** The token of the link the person opened, until they have chosen a password or go on without. */
export const getInvitation = (): string | null => invitation;
export const forgetInvitation = (): void => {
  invitation = null;
  listeners.forEach((listener) => listener());
};
export const subscribeInvitation = (listener: () => void): (() => void) => {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
};

/** The address of the link for this token. */
export const invitationLink = (token: string): string =>
  `${window.location.origin}${import.meta.env.BASE_URL}#invite=${token}`;

/** Whether the app is open under an address that means another computer on each computer. */
export const isOnlyHere = (): boolean => /^(localhost|127\.|\[::1\])/.test(window.location.hostname);
