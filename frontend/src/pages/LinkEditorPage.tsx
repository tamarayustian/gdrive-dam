import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
} from "react";
import { useAuth } from "../auth/AuthContext";
import { AppHeader } from "../components/AppHeader";
import { api, isAbortError } from "../lib/api";
import { absolutePublicUrl, actorDisplayName, errorMessage, formatDate, formatDateTime } from "../lib/format";
import { Link, navigate } from "../lib/router";
import type {
  LinkDetail,
  LinkSnapshotItem,
  SearchHit,
  SearchRequest,
} from "../lib/types";

const PER_PAGE = 24;

interface LinkEditorPageProps {
  linkId?: string;
}

function snapshotFromHit(item: SearchHit): LinkSnapshotItem {
  return {
    id: item.id,
    name: item.name,
    mime: item.mime,
    media_type: item.media_type,
    status: "ready",
    capture_time: item.capture_time,
  };
}

export function LinkEditorPage({ linkId }: LinkEditorPageProps) {
  const { capabilities } = useAuth();
  const canManageLinks = capabilities?.manage_links === true;
  const [createdLink, setCreatedLink] = useState<LinkDetail | null>(null);
  const isNew = !linkId && !createdLink;
  const effectiveLinkId = linkId ?? createdLink?.id ?? null;

  const [link, setLink] = useState<LinkDetail | null>(null);
  const [loading, setLoading] = useState(Boolean(linkId));
  const [loadError, setLoadError] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [downloadEnabled, setDownloadEnabled] = useState(true);
  const [note, setNote] = useState("");
  const [selected, setSelected] = useState<LinkSnapshotItem[]>([]);
  const [baselineIds, setBaselineIds] = useState<string[]>([]);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [needsDownloadRetry, setNeedsDownloadRetry] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);

  const [queryText, setQueryText] = useState("");
  const [results, setResults] = useState<SearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const loadSeq = useRef(0);
  const searchSeq = useRef(0);

  const loadLink = useCallback(
    async (signal?: AbortSignal) => {
      if (!linkId) return;
      const seq = ++loadSeq.current;
      setLoading(true);
      setLoadError(null);
      try {
        const detail = await api.getLink(linkId, signal);
        if (seq !== loadSeq.current || signal?.aborted) return;
        setLink(detail);
        setTitle(detail.title ?? "");
        setDownloadEnabled(detail.download_enabled !== false);
        setNote(detail.last_change_note ?? "");
        const items = Array.isArray(detail.items) ? detail.items : [];
        setSelected(items);
        setBaselineIds(items.map((item) => item.id));
      } catch (caught) {
        if (seq !== loadSeq.current || signal?.aborted) return;
        if (isAbortError(caught)) return;
        setLoadError(errorMessage(caught));
      } finally {
        if (seq === loadSeq.current && !signal?.aborted) setLoading(false);
      }
    },
    [linkId],
  );

  useEffect(() => {
    if (!canManageLinks || !linkId) return;
    setCreatedLink(null);
    setLink(null);
    setLoading(true);
    setLoadError(null);
    setActionError(null);
    setNotice(null);
    setNeedsDownloadRetry(false);
    setTitle("");
    setDownloadEnabled(true);
    setNote("");
    setSelected([]);
    setBaselineIds([]);
    const controller = new AbortController();
    void loadLink(controller.signal);
    return () => controller.abort();
  }, [canManageLinks, linkId, loadLink]);

  const runLibrarySearch = useCallback(async (query: string) => {
    const seq = ++searchSeq.current;
    setSearching(true);
    setSearchError(null);
    const payload: SearchRequest = { page: 1, per_page: PER_PAGE };
    const cleaned = query.trim();
    if (cleaned) payload.q = cleaned;
    try {
      const response = await api.search(payload);
      if (seq !== searchSeq.current) return;
      setResults(response?.items ?? []);
    } catch (caught) {
      if (seq !== searchSeq.current) return;
      setResults((previous) => previous ?? []);
      setSearchError(errorMessage(caught));
    } finally {
      if (seq === searchSeq.current) setSearching(false);
    }
  }, []);

  useEffect(() => {
    if (!canManageLinks) return;
    void runLibrarySearch("");
  }, [canManageLinks, runLibrarySearch]);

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

  const selectedIds = selected.map((item) => item.id);

  const toggleItem = (item: SearchHit) => {
    setActionError(null);
    setNotice(null);
    setSelected((previous) =>
      previous.some((entry) => entry.id === item.id)
        ? previous.filter((entry) => entry.id !== item.id)
        : [...previous, snapshotFromHit(item)],
    );
  };

  const removeSelected = (id: string) => {
    setActionError(null);
    setNotice(null);
    setSelected((previous) => previous.filter((entry) => entry.id !== id));
  };

  const handleSearchSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void runLibrarySearch(queryText);
  };

  const handleSaveDetails = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busy) return;
    setActionError(null);
    setNotice(null);
    const cleanedTitle = title.trim();
    if (!cleanedTitle) {
      setActionError("Enter a link title.");
      return;
    }
    const cleanedNote = note.trim();

    if (isNew) {
      if (selected.length === 0) {
        setActionError("Select at least one library item for the snapshot.");
        return;
      }
      setBusy("details");
      try {
        const created = await api.createLink({
          title: cleanedTitle,
          item_ids: selectedIds,
          ...(cleanedNote ? { note: cleanedNote } : {}),
        });
        // Persist the created link immediately so a failed follow-up PATCH can
        // never trigger a duplicate POST on retry.
        setCreatedLink(created);
        setLink(created);
        setTitle(created.title ?? cleanedTitle);
        setDownloadEnabled(created.download_enabled !== false);
        setNote(created.last_change_note ?? cleanedNote);
        const createdItems = Array.isArray(created.items) ? created.items : selected;
        setSelected(createdItems);
        setBaselineIds(createdItems.map((item) => item.id));
        if (!downloadEnabled) {
          try {
            await api.updateLink(created.id, { download_enabled: false });
            setNeedsDownloadRetry(false);
          } catch (caught) {
            setNeedsDownloadRetry(true);
            setActionError(
              `The link was created, but downloads could not be turned off (${errorMessage(caught)}). The link is active with downloads still enabled — retry the existing link below; it will not be created again.`,
            );
            return;
          }
        }
        navigate(`/links/${encodeURIComponent(created.id)}`);
      } catch (caught) {
        setActionError(errorMessage(caught));
      } finally {
        setBusy(null);
      }
      return;
    }

    if (!effectiveLinkId) return;
    setBusy("details");
    try {
      const updated = await api.updateLink(effectiveLinkId, {
        title: cleanedTitle,
        download_enabled: downloadEnabled,
        note: cleanedNote,
      });
      setLink(updated);
      setTitle(updated.title ?? cleanedTitle);
      setDownloadEnabled(updated.download_enabled !== false);
      setNote(updated.last_change_note ?? cleanedNote);
      if (createdLink && !updated.download_enabled) setNeedsDownloadRetry(false);
      setNotice("Details saved.");
    } catch (caught) {
      setActionError(errorMessage(caught));
    } finally {
      setBusy(null);
    }
  };

  const handleRetryDisableDownloads = async () => {
    if (!createdLink || busy) return;
    setBusy("retry-downloads");
    setActionError(null);
    setNotice(null);
    try {
      await api.updateLink(createdLink.id, { download_enabled: false });
      setNeedsDownloadRetry(false);
      navigate(`/links/${encodeURIComponent(createdLink.id)}`);
    } catch (caught) {
      setNeedsDownloadRetry(true);
      setActionError(
        `The link was created, but downloads are still enabled (${errorMessage(caught)}). Retry the existing link — it will not be created again.`,
      );
    } finally {
      setBusy(null);
    }
  };

  const handleSaveSnapshot = async () => {
    if (!effectiveLinkId || busy) return;
    setActionError(null);
    setNotice(null);
    if (selected.length === 0) {
      setActionError("Select at least one library item for the snapshot.");
      return;
    }
    setBusy("snapshot");
    try {
      const updated = await api.replaceLinkSelection(effectiveLinkId, {
        item_ids: selectedIds,
      });
      setLink(updated);
      const items = Array.isArray(updated.items) ? updated.items : selected;
      setSelected(items);
      setBaselineIds(items.map((item) => item.id));
      setNotice("Snapshot saved.");
    } catch (caught) {
      setActionError(errorMessage(caught));
    } finally {
      setBusy(null);
    }
  };

  const handleToggleStatus = async () => {
    if (!link || !effectiveLinkId || busy) return;
    setActionError(null);
    setNotice(null);
    const disabling = link.status === "active";
    setBusy("status");
    try {
      const updated = disabling
        ? await api.disableLink(effectiveLinkId)
        : await api.enableLink(effectiveLinkId);
      setLink(updated);
      setNotice(
        disabling
          ? "Link disabled. Its public URL now shows unavailable."
          : "Link re-enabled with the same public URL.",
      );
    } catch (caught) {
      setActionError(errorMessage(caught));
    } finally {
      setBusy(null);
    }
  };

  const handleCopy = async () => {
    if (!link) return;
    setActionError(null);
    setNotice(null);
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Copying is not available in this browser. Copy the link manually.");
      }
      const absoluteUrl = absolutePublicUrl(link.public_url);
      await navigator.clipboard.writeText(absoluteUrl);
      setNotice(`Public link copied: ${absoluteUrl}`);
    } catch (caught) {
      setActionError(errorMessage(caught));
    }
  };

  const snapshotChanged =
    selectedIds.length !== baselineIds.length ||
    selectedIds.some((id) => !baselineIds.includes(id));
  const resultItems = results ?? [];
  const isDisabled = link?.status === "disabled";
  const isActive = link?.status === "active";

  return (
    <>
      <AppHeader />
      <main id="main-content" className="page">
        <div className="page-head">
          <div className="page-head-copy">
            <p className="page-kicker">
              <Link to="/links" className="inline-back">
                Back to links
              </Link>
            </p>
            <h1 className="page-title">
              {isNew ? "Create audience link" : "Edit audience link"}
            </h1>
            <p className="page-lede">
              {isNew
                ? "Choose a title, a fixed snapshot of library items, and whether visitors may download originals."
                : "Rename the link, toggle downloads, deliberately replace its snapshot, or disable and re-enable the same public URL."}
            </p>
          </div>
        </div>

        {actionError ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">The link change could not be saved</p>
              <p className="error-copy">{actionError}</p>
            </div>
            {needsDownloadRetry && createdLink ? (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void handleRetryDisableDownloads()}
                disabled={busy !== null}
              >
                {busy === "retry-downloads" ? "Retrying…" : "Retry disabling downloads"}
              </button>
            ) : null}
          </div>
        ) : null}

        {notice ? (
          <p className="form-success review-notice" role="status">
            {notice}
          </p>
        ) : null}

        {!isNew && loading && !link ? (
          <p className="loading-note" role="status">
            Loading audience link…
          </p>
        ) : null}

        {!isNew && loadError && !link ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">Could not load this audience link</p>
              <p className="error-copy">{loadError}</p>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void loadLink()}
            >
              Try again
            </button>
          </div>
        ) : null}

        {link ? (
          <section className="admin-panel link-status-panel" aria-labelledby="link-status-heading">
            <div className="section-head">
              <div>
                <h2 className="section-title" id="link-status-heading">
                  Public link
                </h2>
                <p className="section-sub">
                  {isActive
                    ? "Active — visitors can open this public gallery."
                    : "Disabled — the public URL shows unavailable until re-enabled."}
                </p>
              </div>
              <span
                className={`status-pill ${isActive ? "status-active" : "status-disabled"}`}
              >
                <span className="status-dot" aria-hidden="true" />
                {isActive ? "Active" : "Disabled"}
              </span>
            </div>
            <div className="link-public-row">
              <a
                className="link-url"
                href={link.public_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                {link.public_url}
              </a>
              <button
                type="button"
                className="btn btn-quiet btn-sm"
                onClick={() => void handleCopy()}
              >
                Copy public link
              </button>
              <a
                className="btn btn-quiet btn-sm"
                href={link.public_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                Open public link
              </a>
              <button
                type="button"
                className="btn btn-sm btn-danger-quiet"
                onClick={() => void handleToggleStatus()}
                disabled={busy !== null}
              >
                {busy === "status"
                  ? "Saving…"
                  : isDisabled
                    ? "Re-enable link"
                    : "Disable link"}
              </button>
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
            </dl>
          </section>
        ) : null}

        {isNew || link ? (
          <>
        <div className="editor-layout">
          <section className="admin-panel" aria-labelledby="link-details-heading">
            <h2 className="section-title" id="link-details-heading">
              Link details
            </h2>
            <p className="panel-intro">
              {isNew
                ? "The public URL is generated when the link is created."
                : "Changes here keep the same public URL and token."}
            </p>
            <form className="editor-form" onSubmit={(event) => void handleSaveDetails(event)} noValidate>
              <div className="form-field">
                <label className="field-label" htmlFor="link-title">
                  Title
                </label>
                <input
                  id="link-title"
                  className="text-input"
                  type="text"
                  value={title}
                  onChange={(event) => setTitle(event.target.value)}
                  autoComplete="off"
                  disabled={busy !== null || (!isNew && loading && !link)}
                />
              </div>
              <label className="checkbox-row" htmlFor="link-download-enabled">
                <input
                  id="link-download-enabled"
                  type="checkbox"
                  checked={downloadEnabled}
                  onChange={(event) => setDownloadEnabled(event.target.checked)}
                  disabled={busy !== null}
                  aria-label="Allow downloads"
                />
                <span>
                  <strong>Allow downloads</strong>
                  <span className="field-help">
                    When off, download buttons are hidden and the server refuses downloads.
                  </span>
                </span>
              </label>
              <div className="form-field">
                <label className="field-label" htmlFor="link-note">
                  Change note (optional)
                </label>
                <input
                  id="link-note"
                  className="text-input"
                  type="text"
                  value={note}
                  onChange={(event) => setNote(event.target.value)}
                  autoComplete="off"
                  disabled={busy !== null}
                />
              </div>
              <div className="editor-actions">
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={busy !== null || (!isNew && loading && !link)}
                >
                  {busy === "details"
                    ? "Saving…"
                    : isNew
                      ? "Create link"
                      : "Save details"}
                </button>
              </div>
            </form>
          </section>

          <section className="admin-panel" aria-labelledby="snapshot-items-heading">
            <div className="section-head">
              <div>
                <h2 className="section-title" id="snapshot-items-heading">
                  Snapshot items
                </h2>
                <p className="section-sub">
                  {selected.length === 0
                    ? "No items selected yet."
                    : `${selected.length} ${selected.length === 1 ? "item" : "items"} in the snapshot`}
                </p>
              </div>
            </div>
            {selected.length === 0 ? (
              <p className="none-text">Select items from the library to include.</p>
            ) : (
              <ul className="snapshot-list">
                {selected.map((item) => (
                  <li key={item.id} className="snapshot-item">
                    <div className="snapshot-copy">
                      <strong>{item.name}</strong>
                      <span>
                        {item.media_type === "video" ? "Video" : "Photo"}
                        {item.capture_time ? ` · ${formatDate(item.capture_time)}` : ""}
                        {` · ${item.mime}`}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="btn btn-quiet btn-sm"
                      aria-label={`Remove ${item.name}`}
                      onClick={() => removeSelected(item.id)}
                      disabled={busy !== null}
                    >
                      Remove
                    </button>
                  </li>
                ))}
              </ul>
            )}

            {!isNew && (link?.unavailable_item_count ?? 0) > 0 ? (
              <p className="panel-note snapshot-unavailable" role="status">
                {link?.unavailable_item_count} linked snapshot{" "}
                {(link?.unavailable_item_count ?? 0) === 1 ? "item is" : "items are"}{" "}
                unavailable (trashed or deleted) and hidden from the public gallery.
                Saving the snapshot replaces the selection with the ready items listed
                above.
              </p>
            ) : null}

            {!isNew ? (
              <>
                <p className="panel-note snapshot-note">
                  New uploads are never added automatically. Saving the snapshot replaces
                  the current selection with the items listed above.
                </p>
                <div className="editor-actions">
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => void handleSaveSnapshot()}
                    disabled={busy !== null || selected.length === 0}
                  >
                    {busy === "snapshot" ? "Saving…" : "Save snapshot"}
                  </button>
                  {snapshotChanged ? (
                    <span className="chip chip-amber">Unsaved snapshot changes</span>
                  ) : null}
                </div>
              </>
            ) : null}
          </section>
        </div>

        <section className="admin-panel" aria-labelledby="library-items-heading">
          <div className="section-head">
            <div>
              <h2 className="section-title" id="library-items-heading">
                Library items
              </h2>
              <p className="section-sub">
                Search ready library items and tick the ones to include.
              </p>
            </div>
          </div>
          <form className="picker-search" onSubmit={handleSearchSubmit}>
            <div className="search-form picker-search-form">
              <label className="sr-only" htmlFor="link-library-search">
                Search library items
              </label>
              <input
                id="link-library-search"
                className="search-input"
                type="search"
                value={queryText}
                onChange={(event) => setQueryText(event.target.value)}
                placeholder="Search library items"
                autoComplete="off"
              />
              <button type="submit" className="btn btn-secondary btn-sm" disabled={searching}>
                {searching ? "Searching…" : "Search items"}
              </button>
            </div>
          </form>
          {searchError ? (
            <p className="form-error" role="alert">
              {searchError}
            </p>
          ) : null}
          {searching && results === null ? (
            <p className="loading-note" role="status">
              Loading library items…
            </p>
          ) : null}
          {results !== null && resultItems.length === 0 && !searching ? (
            <p className="none-text">No ready library items match that search.</p>
          ) : null}
          {resultItems.length > 0 ? (
            <ul className="picker-results">
              {resultItems.map((item) => {
                const checked = selectedIds.includes(item.id);
                return (
                  <li key={item.id} className="picker-item">
                    <label className="picker-label">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleItem(item)}
                        aria-label={`Select ${item.name}`}
                        disabled={busy !== null}
                      />
                      <img
                        className="picker-thumb"
                        src={item.thumbnail_url}
                        alt=""
                        loading="lazy"
                      />
                      <span className="picker-copy">
                        <strong>{item.name}</strong>
                        <span>
                          {item.media_type === "video" ? "Video" : "Photo"}
                          {item.capture_time ? ` · ${formatDate(item.capture_time)}` : ""}
                        </span>
                      </span>
                    </label>
                  </li>
                );
              })}
            </ul>
          ) : null}
        </section>
          </>
        ) : null}
      </main>
    </>
  );
}
