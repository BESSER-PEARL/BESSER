// Signing in with a provider such as Google (sign_in_providers.py of the backend). The page keeps a secret and gives the
// API its SHA-256; the API sends the browser to the provider and, once the person is back, to this app with a code after
// the #. The code opens the session only together with the secret, so only in the window that started the sign-in.
import { useSyncExternalStore } from "react";
import { apiRequest } from "../api/generated/client";
import { errorText } from "../components/runtime/errorText";
import { setSession } from "./session";

export interface OfferedProvider {
  id: string;
  label: string;
  start: string;
  /** The address of the app that the person gets back to. */
  app_url: string;
}

/** One that the app was made for and that lacks something where the backend runs. */
export interface ProviderToSetUp {
  id: string;
  label: string;
  missing: string[];
  redirect_address: string;
}

const KEY = "besser.sign-in";
const AGAIN = "Please try again.";
const PROBLEMS = new Map([
  ["too_many", "Too many attempts. Wait 15 minutes, then try again."],
  ["unreachable", "Signing in this way does not work at the moment. Please try again later."],
  ["set_up", "Signing in this way is not set up right yet. Whoever runs the app finds what to correct in the log of its backend."],
  ["expired", `This sign-in took too long, or it began in another window or at another address of this app. ${AGAIN}`],
  ["cancelled", "You stopped signing in."],
  ["not_ready", "This app has no account yet. Create the first one with a user name and a password."],
  ["unverified", "This e-mail address is not confirmed as yours, so the app cannot let you in. Ask its administrator for help."],
  ["not_invited", "This sign-in opens no account in this app. If you have used the app before, sign in the same way as then. If not, ask its administrator to add your e-mail address."],
]);

/** The providers that this app is set up for. */
export const offeredProviders = (): Promise<OfferedProvider[]> => apiRequest<OfferedProvider[]>("GET", "/auth/providers");

/** For an administrator: the others, and what they lack. */
export const providersToSetUp = (): Promise<ProviderToSetUp[]> =>
  apiRequest<ProviderToSetUp[]>("GET", "/auth/providers/to-set-up");

interface Return {
  /** Whether the person is back from a provider and the session is about to open. */
  busy: boolean;
  problem: string;
}

let state: Return = { busy: false, problem: "" };
const listeners = new Set<() => void>();
const change = (next: Return): void => {
  state = next;
  listeners.forEach((listener) => listener());
};
const subscribe = (listener: () => void): (() => void) => {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
};

/** How the last sign-in with a provider goes. */
export const useReturn = (): Return => useSyncExternalStore(subscribe, () => state);
export const forgetProblem = (): void => change({ busy: false, problem: "" });

const base64url = (bytes: Uint8Array): string =>
  window.btoa(String.fromCharCode(...Array.from(bytes))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");

/** Leaves for the provider. The person comes back to `address`, a path of this app. */
export const signInWith = async (provider: OfferedProvider, address: string): Promise<void> => {
  forgetProblem();
  if (new URL(provider.app_url).origin !== window.location.origin) { // it would end at an app that did not start it
    change({ busy: false, problem: `Signing in with ${provider.label} works only at ${provider.app_url}. Open the app there, or sign in with a user name and a password.` });
    return;
  }
  if (!window.crypto?.subtle) { // a browser has it only on https and on this computer
    change({ busy: false, problem: `Signing in with ${provider.label} needs a secure address: open this app with https.` });
    return;
  }
  const secret = base64url(window.crypto.getRandomValues(new Uint8Array(32)));
  const hash = await window.crypto.subtle.digest("SHA-256", new TextEncoder().encode(secret));
  try {
    window.sessionStorage.setItem(KEY, JSON.stringify({ secret, address }));
  } catch {
    change({ busy: false, problem: `Signing in with ${provider.label} needs a browser that lets this page keep data.` });
    return;
  }
  window.location.assign(`${provider.start}?challenge=${base64url(new Uint8Array(hash))}`);
};

/** What `signInWith` kept, once. */
const takeKept = (): { secret?: string; address?: string } => {
  try {
    const kept = JSON.parse(window.sessionStorage.getItem(KEY) ?? "null");
    window.sessionStorage.removeItem(KEY);
    return kept ?? {};
  } catch {
    return {};
  }
};

const open = async (code: string, secret: string): Promise<void> => {
  change({ busy: true, problem: "" });
  try {
    const opened = await apiRequest<{ access_token: string; expires_at: string }>(
      "POST", "/auth/exchange", { body: { code, verifier: secret } });
    setSession(opened.access_token, opened.expires_at);
    forgetProblem();
  } catch (err) {
    change({ busy: false, problem: errorText(err) }); // not in the console: the error holds the code
  }
};

// Back from the provider: before the app reads its address, the code is taken out of it and the page is the one the
// person wanted.
const [, name, value] = /^#(sign-in|sign-in-problem)=([\w-]+)$/.exec(window.location.hash) ?? [];
if (name) {
  const { secret, address } = takeKept();
  window.history.replaceState(null, "", address ?? window.location.pathname + window.location.search);
  if (name === "sign-in-problem") change({ busy: false, problem: PROBLEMS.get(value) ?? `Signing in did not work. ${AGAIN}` });
  else if (secret) open(value, secret);
  else change({ busy: false, problem: PROBLEMS.get("expired")! });
}
