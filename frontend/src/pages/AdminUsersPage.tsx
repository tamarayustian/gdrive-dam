import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useAuth } from "../auth/AuthContext";
import { AppHeader } from "../components/AppHeader";
import { api, isAbortError } from "../lib/api";
import { errorMessage, roleLabel, ROLE_LABELS, ROLE_ORDER } from "../lib/format";
import type { AdminUser, Role } from "../lib/types";

function sortUsers(users: AdminUser[]): AdminUser[] {
  return [...users].sort((a, b) => a.email.toLowerCase().localeCompare(b.email.toLowerCase()));
}

export function AdminUsersPage() {
  const { role } = useAuth();
  const isMaintainer = role === "maintainer";
  const assignableRoles: Role[] = isMaintainer
    ? ROLE_ORDER
    : ROLE_ORDER.filter((candidate) => candidate !== "maintainer");

  const [users, setUsers] = useState<AdminUser[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [email, setEmail] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [newRole, setNewRole] = useState<Role>("regular_member");
  const [creating, setCreating] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [pendingUserId, setPendingUserId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const loadSeq = useRef(0);

  const loadUsers = useCallback(async (signal?: AbortSignal) => {
    const seq = ++loadSeq.current;
    setLoading(true);
    setLoadError(null);
    try {
      const result = await api.listUsers(true, signal);
      if (seq !== loadSeq.current || signal?.aborted) return;
      setUsers(sortUsers(Array.isArray(result) ? result : []));
    } catch (caught) {
      if (seq !== loadSeq.current || signal?.aborted) return;
      if (isAbortError(caught)) return;
      setLoadError(errorMessage(caught));
    } finally {
      if (seq === loadSeq.current && !signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadUsers(controller.signal);
    return () => controller.abort();
  }, [loadUsers]);

  const handleCreate = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (creating) return;
    setFormError(null);
    setStatusMessage(null);
    const cleanedEmail = email.trim();
    if (!cleanedEmail) {
      setFormError("Enter an email address.");
      return;
    }
    const chosenRole = assignableRoles.includes(newRole) ? newRole : "regular_member";
    const payload: { email: string; role: Role; display_name?: string } = {
      email: cleanedEmail,
      role: chosenRole,
    };
    const cleanedName = displayName.trim();
    if (cleanedName) payload.display_name = cleanedName;

    setCreating(true);
    try {
      const created = await api.createUser(payload);
      setUsers((previous) => sortUsers([...(previous ?? []), created]));
      setEmail("");
      setDisplayName("");
      setNewRole("regular_member");
      setStatusMessage(`Added ${created.email} to the approved list.`);
    } catch (caught) {
      setFormError(errorMessage(caught));
    } finally {
      setCreating(false);
    }
  };

  const handleUpdate = async (target: AdminUser, patch: { role?: Role; status?: "active" | "disabled" }) => {
    if (pendingUserId) return;
    setActionError(null);
    setStatusMessage(null);
    setPendingUserId(target.id);
    try {
      const updated = await api.updateUser(target.id, patch);
      setUsers((previous) =>
        previous
          ? sortUsers(previous.map((user) => (user.id === target.id ? updated : user)))
          : previous,
      );
      setStatusMessage(`Updated ${updated.email}.`);
    } catch (caught) {
      setActionError(errorMessage(caught));
    } finally {
      setPendingUserId(null);
    }
  };

  const rows = useMemo(() => users ?? [], [users]);
  const actionsBusy = pendingUserId !== null;

  return (
    <>
      <AppHeader />
      <main id="main-content" className="page admin-page">
        <div className="page-head">
          <div className="page-head-copy">
            <p className="page-kicker">Administration</p>
            <h1 className="page-title">Users &amp; access</h1>
            <p className="page-lede">
              Manage who can enter the film library. New people must be approved here
              before their Google account can sign in.
            </p>
          </div>
        </div>

        <section className="admin-panel" aria-labelledby="add-user-heading">
          <h2 className="section-title" id="add-user-heading">
            Add an approved user
          </h2>
          <p className="panel-intro">
            Add the Google email address they will sign in with. They cannot create
            their own account.
          </p>
          <form className="add-user-form" onSubmit={(event) => void handleCreate(event)} noValidate>
            <div className="form-field">
              <label className="field-label" htmlFor="add-user-email">
                Email
              </label>
              <input
                id="add-user-email"
                className="text-input"
                type="email"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                placeholder="name@example.org"
                autoComplete="off"
                required
              />
            </div>
            <div className="form-field">
              <label className="field-label" htmlFor="add-user-name">
                Display name
              </label>
              <input
                id="add-user-name"
                className="text-input"
                type="text"
                value={displayName}
                onChange={(event) => setDisplayName(event.target.value)}
                placeholder="Optional"
                autoComplete="off"
              />
            </div>
            <div className="form-field">
              <label className="field-label" htmlFor="add-user-role">
                Role
              </label>
              <select
                id="add-user-role"
                className="table-select"
                value={newRole}
                onChange={(event) => setNewRole(event.target.value as Role)}
              >
                {assignableRoles.map((candidate) => (
                  <option key={candidate} value={candidate}>
                    {ROLE_LABELS[candidate]}
                  </option>
                ))}
              </select>
            </div>
            <div className="form-field add-user-submit">
              <button type="submit" className="btn btn-primary" disabled={creating}>
                {creating ? "Adding…" : "Add approved user"}
              </button>
            </div>
          </form>
          {!isMaintainer ? (
            <p className="field-help">
              Leaders can manage team members and regular members. Only a maintainer
              can grant or change the maintainer role.
            </p>
          ) : null}
          {formError ? (
            <p className="form-error" role="alert">
              {formError}
            </p>
          ) : null}
          {statusMessage ? (
            <p className="form-success" role="status">
              {statusMessage}
            </p>
          ) : null}
        </section>

        <section className="admin-panel" aria-labelledby="user-list-heading">
          <div className="section-head">
            <div>
              <h2 className="section-title" id="user-list-heading">
                Approved users
              </h2>
              <p className="section-sub">
                {users ? `${users.length} ${users.length === 1 ? "account" : "accounts"}` : "Loading accounts"}
              </p>
            </div>
            <button
              type="button"
              className="btn btn-quiet btn-sm"
              onClick={() => void loadUsers()}
              disabled={loading}
            >
              Refresh list
            </button>
          </div>

          {actionError ? (
            <div className="error-panel" role="alert">
              <div>
                <p className="error-title">The change was not saved</p>
                <p className="error-copy">{actionError}</p>
              </div>
            </div>
          ) : null}

          {loading && users === null ? (
            <p className="loading-note" role="status">
              Loading users…
            </p>
          ) : null}

          {loadError ? (
            <div className="error-panel" role="alert">
              <div>
                <p className="error-title">Could not load users</p>
                <p className="error-copy">{loadError}</p>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void loadUsers()}
              >
                Try again
              </button>
            </div>
          ) : null}

          {users !== null && rows.length === 0 && !loading && !loadError ? (
            <p className="none-text">No approved users yet. Add the first one above.</p>
          ) : null}

          {rows.length > 0 ? (
            <div className="user-table-wrap">
              <table className="user-table">
                <caption className="sr-only">Approved library users</caption>
                <thead>
                  <tr>
                    <th scope="col">User</th>
                    <th scope="col">Role</th>
                    <th scope="col">Status</th>
                    <th scope="col">Last sign-in</th>
                    <th scope="col">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((user) => {
                    const lockedForLeader = !isMaintainer && user.role === "maintainer";
                    const isPending = pendingUserId === user.id;
                    const isActive = user.status === "active";
                    return (
                      <tr key={user.id}>
                        <td data-label="User">
                          <div className="user-cell">
                            {user.display_name ? (
                              <strong className="user-cell-name">{user.display_name}</strong>
                            ) : null}
                            <span className="user-cell-email">{user.email}</span>
                          </div>
                        </td>
                        <td data-label="Role">
                          {lockedForLeader ? (
                            <div className="locked-cell">
                              <span className="chip chip-muted">{roleLabel(user.role)}</span>
                              <span className="field-help">
                                Only a maintainer can modify maintainer accounts.
                              </span>
                            </div>
                          ) : (
                            <select
                              className="table-select table-select-sm"
                              aria-label={`Role for ${user.email}`}
                              value={user.role}
                              onChange={(event) =>
                                void handleUpdate(user, { role: event.target.value as Role })
                              }
                              disabled={actionsBusy}
                            >
                              {(isMaintainer || user.role === "maintainer"
                                ? ROLE_ORDER
                                : assignableRoles
                              ).map((candidate) => (
                                <option key={candidate} value={candidate}>
                                  {ROLE_LABELS[candidate]}
                                </option>
                              ))}
                            </select>
                          )}
                        </td>
                        <td data-label="Status">
                          <span
                            className={`status-pill ${isActive ? "status-active" : "status-disabled"}`}
                          >
                            <span className="status-dot" aria-hidden="true" />
                            {isActive ? "Active" : "Disabled"}
                          </span>
                        </td>
                        <td data-label="Last sign-in">
                          {user.last_login_at ? (
                            <span className="muted-cell">
                              {new Date(user.last_login_at).toLocaleDateString("en-US", {
                                year: "numeric",
                                month: "short",
                                day: "numeric",
                              })}
                            </span>
                          ) : (
                            <span className="muted-cell">Never</span>
                          )}
                        </td>
                        <td data-label="Actions">
                          {lockedForLeader ? (
                            <span className="muted-cell">—</span>
                          ) : (
                            <button
                              type="button"
                              className={`btn btn-sm ${isActive ? "btn-danger-quiet" : "btn-secondary"}`}
                              aria-label={`${isActive ? "Disable" : "Enable"} ${user.email}`}
                              onClick={() =>
                                void handleUpdate(user, {
                                  status: isActive ? "disabled" : "active",
                                })
                              }
                              disabled={actionsBusy}
                            >
                              {isPending ? "Saving…" : isActive ? "Disable" : "Enable"}
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : null}
        </section>
      </main>
    </>
  );
}
