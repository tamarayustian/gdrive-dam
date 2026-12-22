import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import {
  apiFetch,
  clearCsrfToken,
  setCsrfToken,
} from "../lib/api";
import type { Capabilities, Me, Role } from "../lib/types";
import { errorMessage } from "../lib/format";

export type AuthStatus =
  | "loading"
  | "authenticated"
  | "unauthenticated"
  | "denied"
  | "error";

export interface AuthContextValue {
  status: AuthStatus;
  user: Me | null;
  role: Role | null;
  capabilities: Capabilities | null;
  csrf: string | null;
  deniedCode: string | null;
  deniedMessage: string | null;
  error: string | null;
  isLoading: boolean;
  signingOut: boolean;
  logoutError: string | null;
  refresh: () => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

function statusOf(error: unknown): number {
  if (error && typeof error === "object" && "status" in error) {
    const status = Number((error as { status?: unknown }).status);
    return Number.isFinite(status) ? status : 0;
  }
  return 0;
}

function codeOf(error: unknown): string | null {
  if (error && typeof error === "object" && "code" in error) {
    const code = (error as { code?: unknown }).code;
    if (typeof code === "string" && code) return code;
  }
  return null;
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>("loading");
  const [user, setUser] = useState<Me | null>(null);
  const [deniedCode, setDeniedCode] = useState<string | null>(null);
  const [deniedMessage, setDeniedMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [signingOut, setSigningOut] = useState(false);
  const [logoutError, setLogoutError] = useState<string | null>(null);

  const loadSession = useCallback(async () => {
    setStatus("loading");
    setError(null);
    setDeniedCode(null);
    setDeniedMessage(null);
    try {
      const me = await apiFetch<Me>("/api/auth/me");
      if (
        !me ||
        typeof me !== "object" ||
        typeof me.id !== "string" ||
        typeof me.role !== "string" ||
        typeof me.csrf_token !== "string"
      ) {
        clearCsrfToken();
        setUser(null);
        setStatus("error");
        setError("We couldn’t read your session. Please try signing in again.");
        return;
      }
      setCsrfToken(me.csrf_token);
      setUser(me);
      setStatus("authenticated");
    } catch (caught) {
      clearCsrfToken();
      setUser(null);
      const httpStatus = statusOf(caught);
      if (httpStatus === 401) {
        setStatus("unauthenticated");
      } else if (httpStatus === 403) {
        setStatus("denied");
        setDeniedCode(codeOf(caught));
        setDeniedMessage(errorMessage(caught));
      } else {
        setStatus("error");
        setError(errorMessage(caught));
      }
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    // Avoid setting state after the provider unmounts in tests/navigation.
    const run = async () => {
      if (cancelled) return;
      await loadSession();
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [loadSession]);

  const clearLocalSession = useCallback(() => {
    clearCsrfToken();
    setUser(null);
    setDeniedCode(null);
    setDeniedMessage(null);
    setStatus("unauthenticated");
  }, []);

  const logout = useCallback(async () => {
    if (signingOut) return;
    setSigningOut(true);
    setLogoutError(null);
    try {
      await apiFetch("/auth/logout", { method: "POST" });
      clearLocalSession();
    } catch (caught) {
      if (statusOf(caught) === 401) {
        clearLocalSession();
      } else {
        setLogoutError(errorMessage(caught));
      }
    } finally {
      setSigningOut(false);
    }
  }, [clearLocalSession, signingOut]);

  const value = useMemo<AuthContextValue>(
    () => ({
      status,
      user,
      role: user?.role ?? null,
      capabilities: user?.capabilities ?? null,
      csrf: user?.csrf_token ?? null,
      deniedCode,
      deniedMessage,
      error,
      isLoading: status === "loading",
      signingOut,
      logoutError,
      refresh: loadSession,
      logout,
    }),
    [
      status,
      user,
      deniedCode,
      deniedMessage,
      error,
      signingOut,
      logoutError,
      loadSession,
      logout,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return context;
}
