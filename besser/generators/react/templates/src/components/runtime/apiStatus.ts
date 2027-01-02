// Whether the app's API answers. A request that gets no answer is not proof (a browser also hides some server errors),
// so the API's health route is asked then. While the API is silent it is asked again every few seconds, and when it
// answers, every component that shows data loads it again.
import axios from "axios";
import { useSyncExternalStore } from "react";
import { API_BASE_URL, apiUrl } from "../../api/generated/client";
import { notifyDataChanged } from "./dataVersion";

const ASK_AGAIN_MS = 5000;

let silent = false;
let asking: Promise<boolean> | undefined;
let nextTime: ReturnType<typeof setTimeout> | undefined;
const listeners = new Set<() => void>();

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
};

const settle = (answers: boolean): boolean => {
  asking = undefined;
  const wasSilent = silent;
  silent = !answers;
  if (silent) nextTime = setTimeout(askApi, ASK_AGAIN_MS);
  if (silent !== wasSilent) listeners.forEach((listener) => listener());
  if (wasSilent && answers) notifyDataChanged();
  return answers;
};

/** Ask the API now: true when it answers, whatever it says. */
export const askApi = (): Promise<boolean> => {
  clearTimeout(nextTime);
  asking = asking ?? fetch(apiUrl("/health"), { cache: "no-store", signal: AbortSignal.timeout(ASK_AGAIN_MS) })
    .then(() => settle(true), () => settle(false));
  return asking;
};

/** True while the API does not answer. */
export const useApiSilent = (): boolean => useSyncExternalStore(subscribe, () => silent);

/** What to tell somebody whose save got no answer; undefined when it got one, which `errorText` puts into words. */
export const unansweredSave = async (err: any): Promise<string | undefined> => {
  if (err?.response?.status || err?.status) return undefined;
  return (await askApi())
    ? "This could not be saved. Please try again; if it fails again, the log of the app's API may say why."
    : "The app's API does not answer. What you entered stays here: save again once it does.";
};

// Every request of the app goes through axios: the typed client's, the components' and those of hand-written code.
axios.interceptors.response.use(undefined, (error) => {
  if (axios.isAxiosError(error) && !error.response && !axios.isCancel(error)
      && axios.getUri(error.config).startsWith(API_BASE_URL)) {
    askApi();
  }
  return Promise.reject(error);
});
