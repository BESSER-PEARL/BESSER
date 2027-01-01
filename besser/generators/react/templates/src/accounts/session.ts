// Who is signed in, for the requests of the app: the token of the session, kept in this browser until it ends. The API
// decides how long that is. Every request to the API carries the token, and an answer that it is no longer valid ends
// the session here. The app sends all its requests through axios; one made with fetch() adds the header itself:
// { headers: { Authorization: `Bearer ${getToken()}` } }.
import axios, { AxiosRequestConfig } from "axios";
import { API_BASE_URL } from "../api/generated/client";

interface Session {
  token: string;
  expires_at: string;
}

const KEY = "besser.session";
const HEADER = "Authorization";
// Their 401 says that a password is wrong, not that the session has ended
const ASKS_FOR_A_PASSWORD = ["/auth/sign-in", "/auth/password"];
const API = new URL(`${API_BASE_URL}/`, window.location.href);

/** What this browser keeps: a session, or that the API ended the last one. */
const stored = (): { session: Session | null; refused: boolean } => {
  try {
    const kept = JSON.parse(window.localStorage.getItem(KEY) ?? "null");
    return { session: typeof kept?.token === "string" ? kept : null, refused: kept?.refused === true };
  } catch {
    return { session: null, refused: false }; // not readable, or a browser that keeps nothing for this page
  }
};

let { session, refused } = stored();
const listeners = new Set<() => void>();

const change = (next: Session | null, byApi = false): void => {
  session = next;
  refused = byApi;
  listeners.forEach((listener) => listener());
};

const store = (next: Session | { refused: true } | null): void => {
  try {
    if (next) window.localStorage.setItem(KEY, JSON.stringify(next));
    else window.localStorage.removeItem(KEY);
  } catch (err) {
    console.warn("[accounts] This browser does not keep the session: it ends when the page is closed.", err);
  }
};

export const getToken = (): string | null => session?.token ?? null;

/** How many milliseconds the session still lasts, by the clock of this device. */
export const timeLeft = (): number => Date.parse(session?.expires_at ?? "") - Date.now() || 0;

/** Whether the API ended the last session, rather than the person who signed out. */
export const wasRefused = (): boolean => refused;

export const setSession = (token: string, expiresAt: string): void => {
  const next = { token, expires_at: expiresAt };
  store(next);
  change(next);
};

export const endSession = (byApi = false): void => {
  store(byApi ? { refused: true } : null);
  change(null, byApi);
};

export const subscribe = (listener: () => void): (() => void) => {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
};

// Signing in or out in one tab does so in the others
window.addEventListener("storage", (event) => {
  if (event.key !== KEY && event.key !== null) return;
  const kept = stored();
  change(kept.session, kept.refused);
});

/** The path of a request below the API's address; null for a request to anywhere else, which must not get the token. */
const apiPath = (config: AxiosRequestConfig): string | null => {
  let address: URL;
  try {
    address = new URL(axios.getUri(config), window.location.href);
  } catch {
    return null; // not an address: the request fails by itself, without the token
  }
  const { origin, pathname } = address;
  return origin === API.origin && `${pathname}/`.startsWith(API.pathname) ? pathname.slice(API.pathname.length - 1) : null;
};

const bearer = (token: string): string => `Bearer ${token}`;

axios.interceptors.request.use((config) => {
  const token = getToken();
  if (token && !config.headers.has(HEADER) && apiPath(config) !== null) config.headers.set(HEADER, bearer(token));
  return config;
});

axios.interceptors.response.use(undefined, (error) => {
  const token = getToken();
  if (token && axios.isAxiosError(error) && error.config && error.response?.status === 401) {
    const path = apiPath(error.config);
    // The answer to a request of an earlier session says nothing about this one
    const isOfThisSession = error.config.headers.get(HEADER) === bearer(token);
    if (path !== null && isOfThisSession && !ASKS_FOR_A_PASSWORD.includes(path)) endSession(true);
  }
  return Promise.reject(error);
});
