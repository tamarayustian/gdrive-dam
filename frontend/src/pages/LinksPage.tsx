import { useCallback, useEffect, useRef, useState } from "react";
import { useAuth } from "../auth/AuthContext";
import { AppHeader } from "../components/AppHeader";
import { api, isAbortError } from "../lib/api";
import { absolutePublicUrl, actorDisplayName, errorMessage, formatDateTime } from "../lib/format";
import { Link } from "../lib/router";
import type { LinkSummary } from "../lib/types";

export function LinksPage() {
  const { capabilities } = useAuth();
  const canManageLinks = capabilities?.manage_links === true;

  const [links, setLinks] = useState<LinkSummary[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pendingId, setPendingId] = useState<string | null>(null);
  const loadSeq = useRef(0);

  const load = useCallback(async (signal?: AbortSignal) => {
    const seq = ++loadSeq.current;
    setLoading(true);
    setLoadError(null);
    try {
      const result = await api.listLinks(signal);
      if (seq !== loadSeq.current || signal?.aborted) return;
      setLinks(result?.links ?? []);
    } catch (caught) {
      if (seq !== loadSeq.current || signal?.aborted) return;
      if (isAbortError(caught)) return;
      setLoadError(errorMessage(caught));
    } finally {
      if (seq === loadSeq.current && !signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!canManageLinks) return;
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [canManageLinks, load]);

  if (!canManageLinks) {
    return (
      <>
        <AppHeader />
        <main id="main-content" className="page">
          <div className="empty-state access-denied">
            <h1 className="empty-title">Access restricted</h1>
            <p className="empty-copy">
              Audience link management is limited to team members, leaders and
              maintainers. Ask a library maintainer or leader if you need to manage
              shared links.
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

  const handleCopy = async (link: LinkSummary) => {
    setActionError(null);
    setNotice(null);
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Copying is not available in this browser. Copy the link manually.");
      }
      await navigator.clipboard.writeText(absolutePublicUrl(link.public_url));
      setNotice(`Link copied: ${absolutePublicUrl(link.public_url)}`);
    } catch (caught) {
      setActionError(errorMessage(caught));
    }
  };

  const handleStatus = async (link: LinkSummary) => {
    if (pendingId) return;
    const disabling = link.status === "active";
    setPendingId(link.id);
    setActionError(null);
    setNotice(null);
    try {
      if (disabling) await api.disableLink(link.id);
      else await api.enableLink(link.id);
      setPendingId(null);
      setNotice(
        disabling
          ? `Disabled “${link.title}”. The public URL will show unavailable until re-enabled.`
          : `Re-enabled “${link.title}” with the same public URL.`,
      );
      await load();
    } catch (caught) {
      setActionError(errorMessage(caught));
    } finally {
      setPendingId(null);
    }
  };

  return (
    <>
      <AppHeader />
      <main id="main-content" className="page">
        <div className="page-head">
          <div className="page-head-copy">
            <p className="page-kicker">Audience links</p>
            <h1 className="page-title">Shared links</h1>
            <p className="page-lede">
              Share a fixed snapshot of library items with a public link. New uploads are
              never added automatically — edit a snapshot deliberately when needed.
              Audience-link edits do not appear in History.
            </p>
          </div>
          <div className="page-head-actions">
            <button
              type="button"
              className="btn btn-quiet btn-sm"
              onClick={() => void load()}
              disabled={loading}
            >
              Refresh
            </button>
            <Link to="/links/new" className="btn btn-primary">
              New link
            </Link>
          </div>
        </div>

        {loadError ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">Could not load audience links</p>
              <p className="error-copy">{loadError}</p>
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => void load()}>
              Try again
            </button>
          </div>
        ) : null}

        {actionError ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">The link change could not be saved</p>
              <p className="error-copy">{actionError}</p>
            </div>
          </div>
        ) : null}

        {notice ? (
          <p className="form-success review-notice" role="status">
            {notice}
          </p>
        ) : null}

        {loading && links === null ? (
          <p className="loading-note" role="status">
            Loading audience links…
          </p>
        ) : null}

        {links !== null && links.length === 0 && !loading && !loadError ? (
          <div className="empty-state">
            <h2 className="empty-title">No audience links yet</h2>
            <p className="empty-copy">
              Create a link to share a deliberate snapshot of library items with an
              audience that does not sign in.
            </p>
            <div className="empty-actions">
              <Link to="/links/new" className="btn btn-primary">
                Create the first link
              </Link>
            </div>
          </div>
        ) : null}

        {links && links.length > 0 ? (
          <div className="links-list" aria-busy={loading}>
            {links.map((link) => {
              const isActive = link.status === "active";
              const isPending = pendingId === link.id;
              const titleId = `link-${link.id}-title`;
              return (
                <article key={link.id} className="link-card" aria-labelledby={titleId}>
                  <div className="link-card-head">
                    <div className="link-card-title-row">
                      <h2 className="link-title" id={titleId}>
                        {link.title}
                      </h2>
                      <span
                        className={`status-pill ${isActive ? "status-active" : "status-disabled"}`}
                      >
                        <span className="status-dot" aria-hidden="true" />
                        {isActive ? "Active" : "Disabled"}
                      </span>
                      <span className="chip chip-muted">
                        {link.download_enabled ? "Downloads on" : "Downloads off"}
                      </span>
                      <span className="chip chip-sage">
                        {link.item_count} {link.item_count === 1 ? "item" : "items"}
                      </span>
                      {link.unavailable_item_count > 0 ? (
                        <span className="chip chip-amber">
                          {link.unavailable_item_count} unavailable{" "}
                          {link.unavailable_item_count === 1 ? "item" : "items"} hidden
                        </span>
                      ) : null}
                    </div>
                    <a
                      className="link-url"
                      href={link.public_url}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      {link.public_url}
                    </a>
                  </div>

                  <dl className="link-audit">
                    <div>
                      <dt>Created</dt>
                      <dd>
                        {formatDateTime(link.created_at) || "Unknown time"}
                        {" · "}
                        <span>Created by {actorDisplayName(link.created_by_name, link.created_by)}</span>
                      </dd>
                    </div>
                    <div>
                      <dt>Updated</dt>
                      <dd>
                        {formatDateTime(link.updated_at) || "Unknown time"}
                        {" · "}
                        <span>Updated by {actorDisplayName(link.updated_by_name, link.updated_by)}</span>
                      </dd>
                    </div>
                    <div>
                      <dt>Last change note</dt>
                      <dd>{link.last_change_note || "No note"}</dd>
                    </div>
                    {link.unavailable_item_count > 0 ? (
                      <div>
                        <dt>Unavailable items</dt>
                        <dd>
                          {link.unavailable_item_count} linked{" "}
                          {link.unavailable_item_count === 1 ? "item is" : "items are"}{" "}
                          unavailable and hidden from the public gallery. Editing the
                          snapshot replaces membership with the ready items shown.
                        </dd>
                      </div>
                    ) : null}
                  </dl>

                  <div className="link-actions">
                    <Link
                      to={`/links/${encodeURIComponent(link.id)}`}
                      className="btn btn-secondary btn-sm"
                      aria-label={`Edit ${link.title}`}
                    >
                      Edit link
                    </Link>
                    <button
                      type="button"
                      className="btn btn-quiet btn-sm"
                      aria-label={`Copy link for ${link.title}`}
                      onClick={() => void handleCopy(link)}
                    >
                      Copy link
                    </button>
                    <a
                      className="btn btn-quiet btn-sm"
                      href={link.public_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      aria-label={`Open ${link.title}`}
                    >
                      Open public link
                    </a>
                    <button
                      type="button"
                      className={`btn btn-sm ${isActive ? "btn-danger-quiet" : "btn-secondary"}`}
                      aria-label={`${isActive ? "Disable" : "Re-enable"} ${link.title}`}
                      onClick={() => void handleStatus(link)}
                      disabled={pendingId !== null}
                    >
                      {isPending ? "Saving…" : isActive ? "Disable" : "Re-enable"}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        ) : null}
      </main>
    </>
  );
}
