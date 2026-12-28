// The account routes of the API (accounts.py of the backend).
import { apiRequest } from "../api/generated/client";
import { endSession, setSession } from "./session";

export type Role = "administrator" | "member";

export interface Account {
  id: number;
  username: string;
  role: Role;
}

interface SignedIn {
  access_token: string;
  expires_at: string;
  account: Account;
}

const start = async (path: string, username: string, password: string): Promise<void> => {
  const answer = await apiRequest<SignedIn>("POST", path, { body: { username, password } });
  setSession(answer.access_token, answer.expires_at);
};

export const accountsApi = {
  /** Whether the first account is still to be made. */
  isSignUpOpen: async (): Promise<boolean> =>
    (await apiRequest<{ sign_up_open: boolean }>("GET", "/auth/status")).sign_up_open,
  signUp: (username: string, password: string): Promise<void> => start("/auth/sign-up", username, password),
  signIn: (username: string, password: string): Promise<void> => start("/auth/sign-in", username, password),
  signOut: async (): Promise<void> => {
    try {
      await apiRequest("POST", "/auth/sign-out");
    } catch {
      // The error holds the request, with the token of the session: it is not logged
      console.warn("[accounts] The API did not confirm the sign-out.");
    } finally {
      endSession(); // whatever the API says, this browser forgets the session
    }
  },
  own: (): Promise<Account> => apiRequest<Account>("GET", "/auth/account"),
  changePassword: async (current: string, next: string): Promise<void> => {
    await apiRequest("POST", "/auth/password", { body: { current_password: current, new_password: next } });
  },
  list: (): Promise<Account[]> => apiRequest<Account[]>("GET", "/auth/accounts"),
  add: (username: string, password: string, role: Role): Promise<Account> =>
    apiRequest<Account>("POST", "/auth/accounts", { body: { username, password, role } }),
  change: (id: number, changes: { role?: Role; password?: string }): Promise<Account> =>
    apiRequest<Account>("PUT", `/auth/accounts/${id}`, { body: changes }),
  remove: async (id: number): Promise<void> => {
    await apiRequest("DELETE", `/auth/accounts/${id}`);
  },
};
