import { useCallback, useEffect, useRef, useState } from "react";
import { useAuth } from "../auth/AuthContext";
import { AppHeader } from "../components/AppHeader";
import { api, ApiError, isAbortError } from "../lib/api";
import { errorMessage, formatDateTime } from "../lib/format";
import type { HistoryEvent } from "../lib/types";

const PER_PAGE = 48;
const VISIBLE_SCOPES = new Set(["tags", "master_mapping"]);

const ACTION_LABELS: Record<string, string> = {
  apply_tags: "Tagged items",
  create_entity: "Created entity",
  rename_entity: "Renamed entity",
  merge_entities: "Merged entities",
  confirm_cluster: "Confirmed face cluster",
  assign_cluster: "Assigned face cluster",
  ignore_cluster: "Ignored face cluster",
  split_cluster: "Split face cluster",
};

interface ConflictInfo {
  message: string;
  blockingIds: string[];
  conflicts: Array<{
    changeId: string | null;
    reason: string;
    actionType: string | null;
  }>;
}

function actionLabel(event: HistoryEvent): string {
  const raw = event.action || event.action_type;
  if (raw.startsWith("undo_")) {
    const original = raw.slice("undo_".length);
    return `Undo of ${ACTION_LABELS[original] ?? original.replaceAll("_", " ")}`;
  }
  return ACTION_LABELS[raw] ?? raw.replaceAll("_", " ");
}

function payloadStrings(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .map((entry) => {
      if (typeof entry === "string") return entry;
      if (entry && typeof entry === "object" && "label" in entry) {
        const label = (entry as { label?: unknown }).label;
        return typeof label === "string" ? label : null;
      }
      return null;
    })
    .filter((entry): entry is string => Boolean(entry));
}

function eventSummary(event: HistoryEvent): string | null {
  const payload = event.payload ?? {};
  if (event.action_type === "apply_tags" || event.action === "apply_tags") {
    const added = payloadStrings(payload.added);
    const removed = payloadStrings(payload.removed);
    const parts: string[] = [];
    if (added.length > 0) parts.push(`Added ${added.map((label) => `“${label}”`).join(", ")}`);
    if (removed.length > 0) parts.push(`Removed ${removed.map((label) => `“${label}”`).join(", ")}`);
    return parts.length > 0 ? parts.join(" · ") : null;
  }
  const oldName = typeof payload.old_name === "string" ? payload.old_name : null;
  const name = typeof payload.name === "string" ? payload.name : null;
  if (oldName && name) return `${oldName} → ${name}`;
  if (name) return name;
  const sourceName = typeof payload.source_name === "string" ? payload.source_name : null;
  const targetName = typeof payload.target_name === "string" ? payload.target_name : null;
  if (sourceName && targetName) return `${sourceName} → ${targetName}`;
  const entityName = typeof payload.entity_name === "string" ? payload.entity_name : null;
  if (entityName) return entityName;
  const originalAction =
    typeof payload.original_action === "string" ? payload.original_action : null;
  if (originalAction) return ACTION_LABELS[originalAction] ?? originalAction.replaceAll("_", " ");
  return null;
}

function conflictFromError(error: unknown): ConflictInfo | null {
  const detail =
    error instanceof ApiError
      ? error.detail
      : error && typeof error === "object" && "detail" in error
        ? ((error as { detail?: unknown }).detail as Record<string, unknown> | undefined)
        : undefined;
  const status =
    error && typeof error === "object" && "status" in error
      ? (error as { status?: unknown }).status
      : undefined;
  if (status !== 409 && !(detail && "conflicts" in detail)) return null;
  const blocking = Array.isArray(detail?.blocking_change_ids)
    ? detail.blocking_change_ids.map((entry) => String(entry))
    : [];
  const rawConflicts = Array.isArray(detail?.conflicts) ? detail.conflicts : [];
  const conflicts = rawConflicts
    .map((entry) => {
      if (!entry || typeof entry !== "object") return null;
      const record = entry as Record<string, unknown>;
      const reason =
        typeof record.reason === "string"
          ? record.reason
          : typeof record.change_id === "string"
            ? `Change ${record.change_id} overlaps`
            : "A later change overlaps this action";
      return {
        changeId: typeof record.change_id === "string" ? record.change_id : null,
        actionType: typeof record.action_type === "string" ? record.action_type : null,
        reason,
      };
    })
    .filter((entry): entry is NonNullable<typeof entry> => Boolean(entry));
  return { message: errorMessage(error), blockingIds: blocking, conflicts };
}

export function HistoryPage() {
  const { capabilities } = useAuth();
  const canUndo = capabilities?.undo === true;

  const [events, setEvents] = useState<HistoryEvent[] | null>(null);
  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);
  const [perPage, setPerPage] = useState(PER_PAGE);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [conflict, setConflict] = useState<ConflictInfo | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pendingId, setPendingId] = useState<string | null>(null);
  const loadSeq = useRef(0);

  const load = useCallback(async (targetPage: number, signal?: AbortSignal) => {
    const seq = ++loadSeq.current;
    setLoading(true);
    setLoadError(null);
    try {
      const result = await api.getHistory(targetPage, PER_PAGE, signal);
      if (seq !== loadSeq.current || signal?.aborted) return;
      const rawEvents = Array.isArray(result?.events) ? result.events : [];
      // Audience-link edits are never recorded in history; keep a defensive
      // scope filter so non-history rows can never render here.
      setEvents(rawEvents.filter((event) => VISIBLE_SCOPES.has(event.scope)));
      setTotal(Number.isFinite(result?.total) ? result.total : rawEvents.length);
      setPage(result?.page || targetPage);
      setPerPage(result?.per_page || PER_PAGE);
      setHasMore(Boolean(result?.has_more));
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
    void load(1, controller.signal);
    return () => controller.abort();
  }, [load]);

  const handleUndo = async (event: HistoryEvent) => {
    if (pendingId) return;
    setPendingId(event.id);
    setActionError(null);
    setConflict(null);
    setNotice(null);
    try {
      await api.undoChange(event.id);
      setPendingId(null);
      setNotice(`Undid ${actionLabel(event).toLowerCase()}.`);
      await load(page);
    } catch (caught) {
      const conflictInfo = conflictFromError(caught);
      if (conflictInfo) setConflict(conflictInfo);
      else setActionError(errorMessage(caught));
    } finally {
      setPendingId(null);
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / (perPage || PER_PAGE)));

  return (
    <>
      <AppHeader />
      <main id="main-content" className="page">
        <div className="page-head">
          <div className="page-head-copy">
            <p className="page-kicker">Audit trail</p>
            <h1 className="page-title">History</h1>
            <p className="page-lede">
              Every manual tag action and master mapping action is recorded here. Undo
              reverses one action at a time. Audience-link edits are intentionally not
              part of history.
            </p>
          </div>
          <div className="page-head-actions">
            <button
              type="button"
              className="btn btn-quiet btn-sm"
              onClick={() => void load(page)}
              disabled={loading}
            >
              Refresh
            </button>
          </div>
        </div>

        {loadError ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">Could not load history</p>
              <p className="error-copy">{loadError}</p>
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => void load(page)}>
              Try again
            </button>
          </div>
        ) : null}

        {actionError ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">The change could not be undone</p>
              <p className="error-copy">{actionError}</p>
            </div>
          </div>
        ) : null}

        {conflict ? (
          <div className="error-panel conflict-panel" role="alert">
            <div>
              <p className="error-title">This change can’t be undone</p>
              <p className="error-copy">{conflict.message}</p>
              {conflict.blockingIds.length > 0 ? (
                <p className="conflict-blocking">
                  Blocking change IDs: {conflict.blockingIds.join(", ")}
                </p>
              ) : null}
              {conflict.conflicts.length > 0 ? (
                <ul className="conflict-list">
                  {conflict.conflicts.map((entry, index) => (
                    <li key={`${entry.changeId ?? "conflict"}-${index}`}>
                      {entry.reason}
                      {entry.changeId && !entry.reason.includes(entry.changeId)
                        ? ` (${entry.changeId})`
                        : ""}
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          </div>
        ) : null}

        {notice ? (
          <p className="form-success review-notice" role="status">
            {notice}
          </p>
        ) : null}

        {loading && events === null ? (
          <p className="loading-note" role="status">
            Loading history…
          </p>
        ) : null}

        {events !== null && events.length === 0 && !loading && !loadError ? (
          <div className="empty-state">
            <h2 className="empty-title">No recorded actions yet</h2>
            <p className="empty-copy">
              Manual tagging and people/entity mapping actions will appear here.
            </p>
          </div>
        ) : null}

        {events && events.length > 0 ? (
          <div className="history-list" aria-busy={loading}>
            {events.map((event) => {
              const label = actionLabel(event);
              const summary = eventSummary(event);
              const actor = event.actor?.display_name || event.actor?.email || "Unknown actor";
              const isCompensation = event.undo_of_id !== null;
              const showUndo =
                canUndo && event.undoable && !event.undone && event.can_undo !== false;
              const titleId = `history-${event.id}-title`;
              return (
                <article
                  key={event.id}
                  className={`history-entry${isCompensation ? " is-compensation" : ""}${event.undone ? " is-undone" : ""}`}
                  aria-labelledby={titleId}
                >
                  <div className="history-main">
                    <div className="history-head">
                      <h2 className="history-headline" id={titleId}>
                        {label}
                      </h2>
                      <span className="chip chip-muted">{event.scope}</span>
                      {event.undone ? (
                        <span className="history-status is-undone">Undone</span>
                      ) : null}
                      {isCompensation ? (
                        <span className="history-status is-comp">Undo action</span>
                      ) : null}
                    </div>
                    {summary ? <p className="history-summary">{summary}</p> : null}
                    <p className="history-sub">
                      <strong>{actor}</strong>
                      {event.actor?.email ? (
                        <span>
                          {event.actor.email}
                          {event.actor.role ? ` · ${event.actor.role}` : ""}
                        </span>
                      ) : null}
                      {event.created_at ? <span>{formatDateTime(event.created_at)}</span> : null}
                    </p>
                    {event.targets.length > 0 ? (
                      <p className="history-targets">
                        Targets: {event.targets.join(", ")}
                      </p>
                    ) : null}
                  </div>
                  {showUndo ? (
                    <div className="history-side">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        aria-label={`Undo ${label}`}
                        onClick={() => void handleUndo(event)}
                        disabled={pendingId !== null}
                      >
                        {pendingId === event.id ? "Undoing…" : "Undo"}
                      </button>
                    </div>
                  ) : null}
                </article>
              );
            })}

            {totalPages > 1 ? (
              <nav className="pagination" aria-label="History pages">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => void load(page - 1)}
                  disabled={loading || page <= 1}
                >
                  Previous page
                </button>
                <span className="pagination-status">
                  Page {page} of {totalPages}
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => void load(page + 1)}
                  disabled={loading || (!hasMore && page >= totalPages)}
                >
                  Next page
                </button>
              </nav>
            ) : null}
          </div>
        ) : null}
      </main>
    </>
  );
}
