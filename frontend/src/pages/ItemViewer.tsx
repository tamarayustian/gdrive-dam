import { useEffect, useRef, useState } from "react";
import { useAuth } from "../auth/AuthContext";
import { api, isAbortError } from "../lib/api";
import {
  errorMessage,
  formatBytes,
  formatDate,
  formatDuration,
  TAG_KIND_LABELS,
  TAG_KIND_ORDER,
} from "../lib/format";
import type { ItemDetail, ItemTag } from "../lib/types";

interface ItemViewerProps {
  itemId: string;
  onClose: () => void;
}

function segmentLabel(start: number | null, end: number | null): string {
  if (start === null && end === null) return "";
  const from = formatDuration(start ?? 0);
  const to = end !== null ? formatDuration(end) : null;
  return to ? `${from}–${to}` : from;
}

function groupTags(tags: ItemTag[]): Array<{ kind: string; label: string; values: string[] }> {
  const grouped = new Map<string, string[]>();
  for (const tag of tags) {
    if (!tag.label) continue;
    const list = grouped.get(tag.kind) ?? [];
    if (!list.includes(tag.label)) list.push(tag.label);
    grouped.set(tag.kind, list);
  }
  const orderedKinds = [
    ...TAG_KIND_ORDER.filter((kind) => grouped.has(kind)),
    ...Array.from(grouped.keys()).filter((kind) => !TAG_KIND_ORDER.includes(kind as never)),
  ];
  return orderedKinds.map((kind) => ({
    kind,
    label: TAG_KIND_LABELS[kind as keyof typeof TAG_KIND_LABELS] ?? kind,
    values: grouped.get(kind) ?? [],
  }));
}

export function ItemViewer({ itemId, onClose }: ItemViewerProps) {
  const { capabilities } = useAuth();
  const [detail, setDetail] = useState<ItemDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const focusableElements = (): HTMLElement[] => {
      const root = dialogRef.current;
      if (!root) return [];
      return Array.from(
        root.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), video[controls], [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((element) => element.tabIndex !== -1);
    };
    closeRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = focusableElements();
      if (focusable.length === 0) {
        event.preventDefault();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const active = document.activeElement;
      const insideDialog = Boolean(dialogRef.current?.contains(active));
      if (event.shiftKey) {
        if (!insideDialog || active === first) {
          event.preventDefault();
          last.focus();
        }
      } else if (!insideDialog || active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = previousOverflow;
      if (previousFocus && document.contains(previousFocus)) {
        previousFocus.focus();
      }
    };
  }, [onClose]);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setLoading(true);
    setError(null);
    setDetail(null);
    api
      .getItem(itemId, controller.signal)
      .then((result) => {
        if (!active) return;
        setDetail(result);
      })
      .catch((caught) => {
        if (!active) return;
        if (isAbortError(caught)) return;
        setError(errorMessage(caught));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [itemId]);

  const canDownload = capabilities?.use_library === true;
  const isVideo = detail?.media_type === "video";
  const tagGroups = detail ? groupTags(detail.tags) : [];
  const confirmedPeople = detail?.people ?? [];

  return (
    <div
      className="viewer-overlay"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className="viewer-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="viewer-title"
      >
        <div className="viewer-top">
          <button
            ref={closeRef}
            type="button"
            className="btn btn-quiet btn-sm viewer-back"
            onClick={onClose}
          >
            Close viewer
          </button>
          <div className="viewer-heading">
            {detail ? (
              <>
                <div className="viewer-kicker">
                  {detail.events[0] ? <span className="k-event">{detail.events[0]}</span> : null}
                  {detail.capture_time ? (
                    <span>{formatDate(detail.capture_time)}</span>
                  ) : null}
                  <span className="chip chip-muted">
                    {isVideo ? "Video" : "Photo"}
                  </span>
                </div>
                <h2 className="viewer-title" id="viewer-title">
                  {detail.name}
                </h2>
                <p className="viewer-submeta">
                  {detail.mime}
                  {detail.duration_s ? ` · ${formatDuration(detail.duration_s)}` : ""}
                  {detail.size_bytes ? ` · ${formatBytes(detail.size_bytes)}` : ""}
                </p>
              </>
            ) : (
              <h2 className="viewer-title" id="viewer-title">
                Loading item…
              </h2>
            )}
          </div>
          {detail ? (
            <div className="viewer-actions">
              <a
                className="btn btn-secondary btn-sm"
                href={detail.drive_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                Open in Google Drive
              </a>
              {canDownload && detail.download_url ? (
                <a className="btn btn-primary btn-sm" href={detail.download_url}>
                  Download
                </a>
              ) : null}
            </div>
          ) : null}
        </div>

        {loading ? (
          <div className="viewer-state" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" /> Loading item preview…
          </div>
        ) : null}

        {error ? (
          <div className="viewer-state viewer-error" role="alert">
            <p>Could not load this item.</p>
            <p className="field-help">{error}</p>
          </div>
        ) : null}

        {detail ? (
          <>
            <div className={`stage${isVideo ? "" : " is-photo"}`}>
              {isVideo ? (
                <video
                  className="stage-media"
                  controls
                  preload="metadata"
                  src={detail.stream_url}
                  poster={detail.thumbnail_url || undefined}
                  aria-label={`Video: ${detail.name}`}
                >
                  Your browser cannot play this video.
                </video>
              ) : (
                <img
                  className="stage-media"
                  src={detail.thumbnail_url || detail.stream_url}
                  alt={detail.name}
                />
              )}
              <div className="stage-labels">
                <span className="stage-pill">
                  {isVideo ? "Proxy stream" : "Preview"}
                </span>
              </div>
            </div>

            <div className="viewer-grid">
              <div className="viewer-main">
                <section className="auto-block" aria-labelledby="auto-description-heading">
                  <div className="auto-head">
                    <span className="auto-mark" aria-hidden="true">
                      <svg width="18" height="18" viewBox="0 0 24 24">
                        <path
                          d="M12 3v3m0 12v3M4.2 7.5l2.6 1.5m10.4 5.8 2.6 1.5M4.2 16.5l2.6-1.5m10.4-5.8 2.6-1.5M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="1.7"
                          strokeLinecap="round"
                        />
                      </svg>
                    </span>
                    <h3 className="auto-title" id="auto-description-heading">
                      Auto-generated description
                    </h3>
                    <span className="auto-advisory">Advisory — auto-generated</span>
                  </div>
                  {detail.annotations.length > 0 ? (
                    detail.annotations.map((annotation) => (
                      <div key={annotation.id} className="auto-entry">
                        <p className="auto-text">{annotation.description}</p>
                        {annotation.segment_start_s !== null ||
                        annotation.segment_end_s !== null ? (
                          <p className="auto-meta">
                            Segment{" "}
                            {segmentLabel(annotation.segment_start_s, annotation.segment_end_s)}
                            {annotation.model ? ` · ${annotation.model}` : ""}
                          </p>
                        ) : null}
                      </div>
                    ))
                  ) : (
                    <p className="auto-text">No automatic description is available for this item.</p>
                  )}
                  <p className="auto-foot">
                    <svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true">
                      <path
                        d="M12 3 3.8 19.2h16.4L12 3Zm0 5.3v5.6m0 2.7v.2"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.9"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                    Machine-generated and advisory. It may be incomplete or inaccurate —
                    verify against the media before relying on it.
                  </p>
                </section>

                <section aria-labelledby="manual-tags-heading">
                  <h3 className="section-label" id="manual-tags-heading">
                    Manual tags
                  </h3>
                  {tagGroups.length === 0 ? (
                    <p className="none-text">No manual tags yet.</p>
                  ) : (
                    <div className="tag-rows">
                      {tagGroups.map((group) => (
                        <div key={group.kind} className="tag-row">
                          <div className="tag-row-label">{group.label}</div>
                          <div className="chips">
                            {group.values.map((value) => (
                              <span key={value} className="chip chip-sage">
                                {value}
                              </span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                  {confirmedPeople.length > 0 ? (
                    <div className="tag-row">
                      <div className="tag-row-label">Confirmed people</div>
                      <div className="chips">
                        {confirmedPeople.map((name) => (
                          <span key={name} className="chip chip-sage">
                            {name}
                          </span>
                        ))}
                      </div>
                    </div>
                  ) : null}
                </section>
              </div>

              <aside className="detail-panel" aria-label="Item details">
                <h3 className="panel-title">Details</h3>
                <div className="source-block">
                  <div className="source-head">
                    <span className="drive-mark" aria-hidden="true">
                      <svg width="18" height="18" viewBox="0 0 24 24">
                        <path fill="#1a73e8" d="m9.2 3 7.6 13.1H9.2L4.4 8.2 9.2 3Z" />
                        <path fill="#34a853" d="m16.8 16.1-2.1 3.7H5.9l2.2-3.7h8.7Z" />
                        <path fill="#fbbc04" d="M5.9 19.8 3.8 16.1 9.2 6.7l2.2 3.8-5.5 9.3Z" />
                      </svg>
                    </span>
                    <h3 className="source-title">Source file</h3>
                  </div>
                  <p className="panel-note">
                    Google Drive remains the canonical copy of the original. This
                    library shows derived previews only.
                  </p>
                  <dl className="file-facts">
                    <dt>File name</dt>
                    <dd>{detail.name}</dd>
                    <dt>Type</dt>
                    <dd>{detail.mime}</dd>
                    <dt>Captured</dt>
                    <dd>{formatDate(detail.capture_time) || "Unknown"}</dd>
                    {detail.duration_s ? (
                      <>
                        <dt>Duration</dt>
                        <dd>{formatDuration(detail.duration_s)}</dd>
                      </>
                    ) : null}
                    {detail.size_bytes ? (
                      <>
                        <dt>Size</dt>
                        <dd>{formatBytes(detail.size_bytes)}</dd>
                      </>
                    ) : null}
                  </dl>
                </div>
              </aside>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}
