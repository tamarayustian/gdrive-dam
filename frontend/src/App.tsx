import { useEffect } from "react";
import { AuthProvider, useAuth } from "./auth/AuthContext";
import { AppHeader } from "./components/AppHeader";
import { Link, navigate, normalizePath, RouterProvider, usePath } from "./lib/router";
import { AdminUsersPage } from "./pages/AdminUsersPage";
import { EntitiesPage } from "./pages/EntitiesPage";
import { HistoryPage } from "./pages/HistoryPage";
import { LibraryPage } from "./pages/LibraryPage";
import { LinkEditorPage } from "./pages/LinkEditorPage";
import { LinksPage } from "./pages/LinksPage";
import { LoginPage } from "./pages/LoginPage";
import { PeoplePage } from "./pages/PeoplePage";
import { PublicViewerPage } from "./pages/PublicViewerPage";

function FullPageLoading() {
  return (
    <main className="center-screen" id="main-content" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <span>Loading your session…</span>
    </main>
  );
}

function AccessDenied({
  title,
  message,
}: {
  title: string;
  message: string;
}) {
  return (
    <>
      <AppHeader />
      <main id="main-content" className="page">
        <div className="empty-state access-denied">
          <div className="empty-icon" aria-hidden="true">
            <svg width="26" height="26" viewBox="0 0 24 24">
              <rect x="5" y="10.5" width="14" height="9" rx="2" fill="none" stroke="currentColor" strokeWidth="1.7" />
              <path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
            </svg>
          </div>
          <h1 className="empty-title">Access restricted</h1>
          <p className="empty-copy">
            <strong>{title}</strong> {message}
          </p>
          <div className="empty-actions">
            <Link className="btn btn-secondary" to="/">
              Return to library
            </Link>
          </div>
        </div>
      </main>
    </>
  );
}

function NotFound() {
  return (
    <>
      <AppHeader />
      <main id="main-content" className="page">
        <div className="empty-state">
          <div className="empty-icon" aria-hidden="true">
            <svg width="26" height="26" viewBox="0 0 24 24">
              <circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" strokeWidth="1.7" />
              <path d="M9.5 9.3a2.7 2.7 0 1 1 4 2.4c-.9.5-1.5 1.1-1.5 2.1m0 2.7v.2" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
            </svg>
          </div>
          <h1 className="empty-title">Page not found</h1>
          <p className="empty-copy">
            That page isn’t part of the library. Return to search the archive.
          </p>
          <div className="empty-actions">
            <Link className="btn btn-primary" to="/">
              Go to the library
            </Link>
          </div>
        </div>
      </main>
    </>
  );
}

function AppRoutes() {
  const auth = useAuth();
  const rawPath = usePath();
  const path = normalizePath(rawPath);

  useEffect(() => {
    if (
      (auth.status === "unauthenticated" ||
        auth.status === "denied" ||
        auth.status === "error") &&
      path !== "/login"
    ) {
      navigate("/login", { replace: true });
    }
    if (auth.status === "authenticated" && path === "/login") {
      navigate("/", { replace: true });
    }
  }, [auth.status, path]);

  if (auth.status === "loading") {
    return <FullPageLoading />;
  }

  if (auth.status !== "authenticated" || !auth.user) {
    return <LoginPage />;
  }

  if (path === "/login") {
    return <FullPageLoading />;
  }

  if (path === "/") {
    if (auth.capabilities?.use_library) {
      return <LibraryPage />;
    }
    return (
      <AccessDenied
        title="Library access is not enabled."
        message="Ask a library maintainer or leader if you need access to the archive."
      />
    );
  }

  if (path === "/admin/users") {
    const canManage =
      (auth.role === "maintainer" || auth.role === "leader") &&
      auth.capabilities?.manage_allowlist === true;
    if (canManage) {
      return <AdminUsersPage />;
    }
    return (
      <AccessDenied
        title="User management is limited to maintainers and leaders."
        message="Ask a library maintainer or leader if you need access changed."
      />
    );
  }

  if (path === "/people") {
    if (!auth.capabilities?.use_library) {
      return (
        <AccessDenied
          title="Library access is not enabled."
          message="Ask a library maintainer or leader if you need access to the archive."
        />
      );
    }
    return <PeoplePage />;
  }

  if (path === "/entities") {
    if (!auth.capabilities?.use_library) {
      return (
        <AccessDenied
          title="Library access is not enabled."
          message="Ask a library maintainer or leader if you need access to the archive."
        />
      );
    }
    return <EntitiesPage />;
  }

  if (path === "/history") {
    if (!auth.capabilities?.use_library) {
      return (
        <AccessDenied
          title="Library access is not enabled."
          message="Ask a library maintainer or leader if you need access to the archive."
        />
      );
    }
    return <HistoryPage />;
  }

  if (path === "/links") {
    if (auth.capabilities?.manage_links !== true) {
      return (
        <AccessDenied
          title="Audience link management is limited to team members, leaders and maintainers."
          message="Ask a library maintainer or leader if you need to manage shared links."
        />
      );
    }
    return <LinksPage />;
  }

  const linkRoute = parseLinkRoute(path);
  if (linkRoute) {
    if (auth.capabilities?.manage_links !== true) {
      return (
        <AccessDenied
          title="Audience link management is limited to team members, leaders and maintainers."
          message="Ask a library maintainer or leader if you need to manage shared links."
        />
      );
    }
    return linkRoute.kind === "new" ? (
      <LinkEditorPage />
    ) : (
      <LinkEditorPage linkId={linkRoute.id} />
    );
  }

  return <NotFound />;
}

function parseLinkRoute(
  path: string,
): { kind: "new" } | { kind: "edit"; id: string } | null {
  if (!path.startsWith("/links/")) return null;
  const rest = path.slice("/links/".length);
  if (!rest || rest.includes("/")) return null;
  if (rest === "new") return { kind: "new" };
  try {
    return { kind: "edit", id: decodeURIComponent(rest) };
  } catch {
    return { kind: "edit", id: rest };
  }
}

function RootRoutes() {
  const path = normalizePath(usePath());
  if (path === "/s" || path.startsWith("/s/")) {
    const rawToken = path.slice("/s/".length);
    let token = rawToken;
    try {
      token = decodeURIComponent(rawToken);
    } catch {
      token = rawToken;
    }
    return <PublicViewerPage token={token} />;
  }
  return (
    <AuthProvider>
      <AppRoutes />
    </AuthProvider>
  );
}

export default function App() {
  return (
    <RouterProvider>
      <RootRoutes />
    </RouterProvider>
  );
}
