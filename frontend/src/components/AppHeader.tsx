import { useAuth } from "../auth/AuthContext";
import { initials, roleLabel } from "../lib/format";
import { Link } from "../lib/router";

export function AppHeader() {
  const auth = useAuth();
  const { user, role, capabilities, logout, signingOut, logoutError } = auth;
  const canManageUsers =
    (role === "maintainer" || role === "leader") && capabilities?.manage_allowlist === true;

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <header className="app-header">
        <div className="app-header-inner">
          <Link to="/" className="brand" aria-label="HMCC Film Library home">
            <span className="brand-mark" aria-hidden="true">
              H
            </span>
            <span className="brand-text">
              <span className="brand-name">HMCC</span>
              <span className="brand-sub">Film Library</span>
            </span>
          </Link>

          <nav className="app-nav" aria-label="Primary">
            <Link to="/" className="nav-btn">
              Library
            </Link>
            {canManageUsers ? (
              <Link to="/admin/users" className="nav-btn">
                Users &amp; access
              </Link>
            ) : null}
          </nav>

          <div className="header-account">
            <div className="user-chip">
              <span className="avatar avatar-sm" aria-hidden="true">
                {initials(user?.display_name, user?.email)}
              </span>
              <span className="user-meta">
                <span className="user-name">{user?.display_name || user?.email}</span>
                <span className="user-role">{roleLabel(role)}</span>
              </span>
            </div>
            <button
              type="button"
              className="btn btn-quiet btn-sm"
              onClick={() => {
                void logout();
              }}
              disabled={signingOut}
            >
              {signingOut ? "Signing out…" : "Sign out"}
            </button>
          </div>
        </div>
        {logoutError ? (
          <div className="header-alert" role="alert">
            {logoutError}
          </div>
        ) : null}
      </header>
    </>
  );
}
