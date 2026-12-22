import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Dialog } from "../components/Dialog";
import { api, isAbortError } from "../lib/api";
import {
  errorMessage,
  formatBytes,
  formatDate,
  formatDuration,
} from "../lib/format";
import type {
  MediaType,
  PublicFacets,
  PublicItem,
  PublicItemDetail,
  PublicLinkPage,
  PublicSearchRequest,
} from "../lib/types";

const PER_PAGE = 48;

interface PublicFilters {
  query: string;
  mediaType: "" | MediaType;
  personId: string;
  speakerId: string;
  groupId: string;
  eventTags: string[];
}

const EMPTY_FILTERS: PublicFilters = {
  query: "",
  mediaType: "",
  personId: "",
  speakerId: "",
  groupId: "",
  eventTags: [],
};

function emptyFacets(): PublicFacets {
  return { people: [], speakers: [], ministry_groups: [], event_tags: [] };
}

function normalizeFacets(value: PublicFacets | undefined | null): PublicFacets {
  return {
    people: Array.isArray(value?.people) ? value.people : [],
    speakers: Array.isArray(value?.speakers) ? value.speakers : [],
    ministry_groups: Array.isArray(value?.ministry_groups)
      ? value.ministry_groups
      : [],
    event_tags: Array.isArray(value?.event_tags) ? value.event_tags : [],
  };
}

function buildSearchPayload(
  filters: PublicFilters,
  page: number,
): PublicSearchRequest {
  const payload: PublicSearchRequest = { page, per_page: PER_PAGE };
  const cleaned = filters.query.trim();
  if (cleaned) payload.q = cleaned;
  if (filters.personId) payload.person_ids = [filters.personId];
  if (filters.speakerId) payload.speaker_ids = [filters.speakerId];
  if (filters.groupId) payload.ministry_group_ids = [filters.groupId];
  if (filters.eventTags.length > 0) payload.event_tags = [...filters.eventTags];
  if (filters.mediaType) payload.media_type = filters.mediaType;
  return payload;
}

function deriveHasMore(result: {
  has_more?: unknown;
  page?: number;
  per_page?: number;
  total?: number;
}): boolean {
  if (typeof result.has_more === "boolean") return result.has_more;
  const page = Number.isFinite(result.page) ? Number(result.page) : 1;
  const perPage = Number.isFinite(result.per_page) ? Number(result.per_page) : PER_PAGE;
  const total = Number.isFinite(result.total) ? Number(result.total) : 0;
  return page * perPage < total;
}

interface PublicViewerPageProps {
  token: string;
}

function isUnavailableError(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const candidate = error as { status?: unknown; code?: unknown };
  return candidate.status === 404 || candidate.code === "link_unavailable";
}

export function PublicViewerPage({ token }: PublicViewerPageProps) {
  const [status, setStatus] = useState<"loading" | "ready" | "unavailable" | "error">(
    "loading",
  );
  const [loadError, setLoadError] = useState<string | null>(null);
  const [pageData, setPageData] = useState<PublicLinkPage | null>(null);
  const [facets, setFacets] = useState<PublicFacets>(emptyFacets);
  const [items, setItems] = useState<PublicItem[]>([]);
  const [total, setTotal] = useState(0);
  const [currentPage, setCurrentPage] = useState(1);
  const [perPage, setPerPage] = useState(PER_PAGE);
  const [hasMore, setHasMore] = useState(false);
  const [queryText, setQueryText] = useState("");
  const [mediaType, setMediaType] = useState<"" | MediaType>("");
  const [personId, setPersonId] = useState("");
  const [speakerId, setSpeakerId] = useState("");
  const [groupId, setGroupId] = useState("");
  const [eventTags, setEventTags] = useState<string[]>([]);
  const [searching, setSearching] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loadMoreError, setLoadMoreError] = useState<string | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searched, setSearched] = useState(false);
  const activeFiltersRef = useRef<PublicFilters>(EMPTY_FILTERS);
  const modeRef = useRef<"gallery" | "search">("gallery");

  const [selectedItem, setSelectedItem] = useState<PublicItem | null>(null);
  const [detail, setDetail] = useState<PublicItemDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const loadSeq = useRef(0);
  const detailSeq = useRef(0);
  const searchSeq = useRef(0);
  const detailController = useRef<AbortController | null>(null);
  const searchController = useRef<AbortController | null>(null);

  const loadLink = useCallback(
    async (signal?: AbortSignal) => {
      const seq = ++loadSeq.current;
      setStatus("loading");
      setLoadError(null);
      try {
        const result = await api.getPublicLink(token, 1, PER_PAGE, signal);
        if (seq !== loadSeq.current || signal?.aborted) return;
        setPageData(result);
        setFacets(normalizeFacets(result?.facets));
        setItems(Array.isArray(result?.items) ? result.items : []);
        setTotal(Number.isFinite(result?.total) ? result.total : 0);
        setCurrentPage(Number.isFinite(result?.page) ? Number(result.page) : 1);
        setPerPage(Number.isFinite(result?.per_page) ? Number(result.per_page) : PER_PAGE);
        setHasMore(deriveHasMore(result));
        setSearched(false);
        setLoadingMore(false);
        setLoadMoreError(null);
        modeRef.current = "gallery";
        activeFiltersRef.current = EMPTY_FILTERS;
        setStatus("ready");
      } catch (caught) {
        if (seq !== loadSeq.current || signal?.aborted) return;
        if (isAbortError(caught)) return;
        if (isUnavailableError(caught)) {
          setStatus("unavailable");
          return;
        }
        setLoadError(errorMessage(caught));
        setStatus("error");
      }
    },
    [token],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadLink(controller.signal);
    return () => {
      controller.abort();
      detailController.current?.abort();
      searchController.current?.abort();
    };
  }, [loadLink]);

  const runSearch = async (filters: PublicFilters, markSearched: boolean) => {
    if (!pageData) return;
    searchController.current?.abort();
    const controller = new AbortController();
    searchController.current = controller;
    const seq = ++searchSeq.current;
    modeRef.current = "search";
    activeFiltersRef.current = filters;
    setSearching(true);
    setLoadingMore(false);
    setSearchError(null);
    setLoadMoreError(null);
    const payload = buildSearchPayload(filters, 1);
    try {
      const result = await api.searchPublicLink(token, payload, controller.signal);
      if (seq !== searchSeq.current || controller.signal.aborted) return;
      setItems(Array.isArray(result?.items) ? result.items : []);
      setTotal(Number.isFinite(result?.total) ? result.total : 0);
      setCurrentPage(Number.isFinite(result?.page) ? Number(result.page) : 1);
      setPerPage(Number.isFinite(result?.per_page) ? Number(result.per_page) : PER_PAGE);
      setHasMore(deriveHasMore(result));
      setSearched(markSearched);
    } catch (caught) {
      if (seq !== searchSeq.current || controller.signal.aborted) return;
      if (isAbortError(caught)) return;
      if (isUnavailableError(caught)) {
        setStatus("unavailable");
        return;
      }
      setSearchError(errorMessage(caught));
    } finally {
      if (seq === searchSeq.current && !controller.signal.aborted) setSearching(false);
    }
  };

  const handleSearchSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void runSearch(
      { query: queryText, mediaType, personId, speakerId, groupId, eventTags },
      true,
    );
  };

  const handleClearSearch = () => {
    setQueryText("");
    setMediaType("");
    setPersonId("");
    setSpeakerId("");
    setGroupId("");
    setEventTags([]);
    void runSearch(EMPTY_FILTERS, false);
  };

  const toggleEventTag = (tag: string) => {
    setEventTags((previous) =>
      previous.includes(tag)
        ? previous.filter((entry) => entry !== tag)
        : [...previous, tag],
    );
  };

  const loadMore = async () => {
    if (!hasMore || searching || loadingMore) return;
    searchController.current?.abort();
    const controller = new AbortController();
    searchController.current = controller;
    const seq = ++searchSeq.current;
    const nextPage = currentPage + 1;
    setLoadingMore(true);
    setLoadMoreError(null);
    try {
      const result =
        modeRef.current === "search"
          ? await api.searchPublicLink(
              token,
              buildSearchPayload(activeFiltersRef.current, nextPage),
              controller.signal,
            )
          : await api.getPublicLink(token, nextPage, perPage, controller.signal);
      if (seq !== searchSeq.current || controller.signal.aborted) return;
      const nextItems = Array.isArray(result?.items) ? result.items : [];
      setItems((previous) => [...previous, ...nextItems]);
      setTotal(Number.isFinite(result?.total) ? Number(result.total) : total);
      setCurrentPage(
        Number.isFinite(result?.page) ? Number(result.page) : nextPage,
      );
      setPerPage(
        Number.isFinite(result?.per_page) ? Number(result.per_page) : perPage,
      );
      setHasMore(deriveHasMore(result));
    } catch (caught) {
      if (seq !== searchSeq.current || controller.signal.aborted) return;
      if (isAbortError(caught)) return;
      if (isUnavailableError(caught)) {
        setStatus("unavailable");
        return;
      }
      setLoadMoreError(errorMessage(caught));
    } finally {
      if (seq === searchSeq.current && !controller.signal.aborted) {
        setLoadingMore(false);
      }
    }
  };

  const closeDetail = () => {
    detailSeq.current += 1;
    detailController.current?.abort();
    detailController.current = null;
    setSelectedItem(null);
    setDetail(null);
    setDetailError(null);
    setDetailLoading(false);
  };

  const openItem = async (item: PublicItem) => {
    detailController.current?.abort();
    const controller = new AbortController();
    detailController.current = controller;
    const seq = ++detailSeq.current;
    setSelectedItem(item);
    setDetail(null);
    setDetailError(null);
    setDetailLoading(true);
    try {
      const result = await api.getPublicItem(token, item.id, controller.signal);
      if (seq !== detailSeq.current || controller.signal.aborted) return;
      setDetail(result);
    } catch (caught) {
      if (seq !== detailSeq.current || controller.signal.aborted) return;
      if (isAbortError(caught)) return;
      if (isUnavailableError(caught)) {
        closeDetail();
        setStatus("unavailable");
        return;
      }
      setDetailError(errorMessage(caught));
    } finally {
      if (seq === detailSeq.current && !controller.signal.aborted) {
        setDetailLoading(false);
      }
    }
  };

  const downloadEnabled = pageData?.download_enabled === true;
  const detailItem = detail ?? selectedItem;

  return (
    <div className="public-shell">
      <header className="public-top">
        <div className="public-top-inner">
          <div className="brand on-dark static" aria-label="HMCC Film Library shared gallery">
            <span className="brand-mark" aria-hidden="true">
              H
            </span>
            <span className="brand-text">
              <span className="brand-name">HMCC</span>
              <span className="brand-sub">Shared gallery</span>
            </span>
          </div>
          <span className="public-top-label">Shared selection · no sign-in required</span>
        </div>
      </header>

      {status === "loading" ? (
        <main id="main-content" className="public-main">
          <div className="center-screen public-loading" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            <span>Loading this gallery…</span>
          </div>
        </main>
      ) : null}

      {status === "unavailable" ? (
        <main id="main-content" className="public-unavailable">
          <div className="empty-state">
            <div className="empty-icon" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24">
                <rect x="5" y="10.5" width="14" height="9" rx="2" fill="none" stroke="currentColor" strokeWidth="1.7" />
                <path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
              </svg>
            </div>
            <h1 className="empty-title">This gallery is unavailable</h1>
            <p className="empty-copy">
              This shared link may be invalid, disabled, or no longer shared. Ask the
              person who sent it for a current link.
            </p>
          </div>
        </main>
      ) : null}

      {status === "error" ? (
        <main id="main-content" className="public-main">
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">We couldn’t load this gallery</p>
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
        </main>
      ) : null}

      {status === "ready" && pageData ? (
        <main id="main-content" className="public-main">
          <div className="public-head">
            <div className="public-heading">
              <p className="page-kicker">Shared selection</p>
              <h1 className="public-title">{pageData.title}</h1>
              <p className="public-meta">
                {total} {total === 1 ? "item" : "items"}
                {downloadEnabled
                  ? " · downloads available"
                  : " · downloads disabled for this link"}
              </p>
            </div>
          </div>

          <section className="public-search-panel" aria-label="Search this shared selection">
            <form className="public-search-form" onSubmit={handleSearchSubmit}>
              <div className="form-field">
                <label className="field-label" htmlFor="public-gallery-search">
                  Search this gallery
                </label>
                <input
                  id="public-gallery-search"
                  className="text-input"
                  type="search"
                  value={queryText}
                  onChange={(event) => setQueryText(event.target.value)}
                  placeholder="Search within this shared selection"
                  autoComplete="off"
                  disabled={searching}
                />
              </div>
              <div className="form-field">
                <label className="field-label" htmlFor="public-gallery-media">
                  Media type
                </label>
                <select
                  id="public-gallery-media"
                  className="table-select"
                  value={mediaType}
                  onChange={(event) => setMediaType(event.target.value as "" | MediaType)}
                  disabled={searching}
                >
                  <option value="">All media</option>
                  <option value="photo">Photos</option>
                  <option value="video">Videos</option>
                </select>
              </div>
              {facets.people.length > 0 ? (
                <div className="form-field">
                  <label className="field-label" htmlFor="public-gallery-person">
                    Person
                  </label>
                  <select
                    id="public-gallery-person"
                    className="table-select"
                    value={personId}
                    onChange={(event) => setPersonId(event.target.value)}
                    disabled={searching}
                  >
                    <option value="">All people</option>
                    {facets.people.map((person) => (
                      <option key={person.id} value={person.id}>
                        {person.label || person.name}
                      </option>
                    ))}
                  </select>
                </div>
              ) : null}
              {facets.speakers.length > 0 ? (
                <div className="form-field">
                  <label className="field-label" htmlFor="public-gallery-speaker">
                    Speaker
                  </label>
                  <select
                    id="public-gallery-speaker"
                    className="table-select"
                    value={speakerId}
                    onChange={(event) => setSpeakerId(event.target.value)}
                    disabled={searching}
                  >
                    <option value="">All speakers</option>
                    {facets.speakers.map((speaker) => (
                      <option key={speaker.id} value={speaker.id}>
                        {speaker.label || speaker.name}
                      </option>
                    ))}
                  </select>
                </div>
              ) : null}
              {facets.ministry_groups.length > 0 ? (
                <div className="form-field">
                  <label className="field-label" htmlFor="public-gallery-group">
                    Ministry group
                  </label>
                  <select
                    id="public-gallery-group"
                    className="table-select"
                    value={groupId}
                    onChange={(event) => setGroupId(event.target.value)}
                    disabled={searching}
                  >
                    <option value="">All ministry groups</option>
                    {facets.ministry_groups.map((group) => (
                      <option key={group.id} value={group.id}>
                        {group.label || group.name}
                      </option>
                    ))}
                  </select>
                </div>
              ) : null}
              {facets.event_tags.length > 0 ? (
                <fieldset className="form-field public-facet-fieldset">
                  <legend className="field-label">Event tags</legend>
                  <div className="public-facet-options">
                    {facets.event_tags.map((tag) => (
                      <label key={tag} className="public-facet-check">
                        <input
                          type="checkbox"
                          checked={eventTags.includes(tag)}
                          onChange={() => toggleEventTag(tag)}
                          disabled={searching}
                        />
                        <span>{tag}</span>
                      </label>
                    ))}
                  </div>
                </fieldset>
              ) : null}
              <div className="public-search-actions">
                <button type="submit" className="btn btn-primary" disabled={searching}>
                  {searching ? "Searching…" : "Search gallery"}
                </button>
                {queryText ||
                mediaType ||
                personId ||
                speakerId ||
                groupId ||
                eventTags.length > 0 ||
                searched ? (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={handleClearSearch}
                    disabled={searching}
                  >
                    Clear search
                  </button>
                ) : null}
              </div>
            </form>
            {searchError ? (
              <p className="form-error" role="alert">
                {searchError}
              </p>
            ) : null}
          </section>

          <div className="public-results-line">
            <p role="status" aria-live="polite">
              {searching
                ? "Searching this shared selection…"
                : `${total} ${total === 1 ? "item" : "items"}${searched ? " in this shared selection" : ""}`}
            </p>
            <span className="muted">Snapshot only — other library items are not visible.</span>
          </div>

          {items.length === 0 && !searching ? (
            <div className="empty-state">
              <h2 className="empty-title">No items match</h2>
              <p className="empty-copy">
                Try a different search or clear the filter to see the shared selection.
              </p>
            </div>
          ) : null}

          {items.length > 0 ? (
            <ul className="media-grid public-grid" aria-busy={searching}>
              {items.map((item) => (
                <li key={item.id} className="media-card public-card">
                  <div className="media-poster">
                    <img
                      className="poster-image"
                      src={item.thumbnail_url}
                      alt={item.name}
                      loading="lazy"
                    />
                    {item.media_type === "video" ? (
                      <span className="poster-badge">Video</span>
                    ) : null}
                    <button
                      type="button"
                      className="poster-open"
                      aria-label={`Open ${item.name}`}
                      onClick={() => void openItem(item)}
                    />
                  </div>
                  <div className="media-body">
                    <h2 className="media-title">{item.name}</h2>
                    <div className="media-meta">
                      {item.capture_time ? (
                        <span className="media-date">{formatDate(item.capture_time)}</span>
                      ) : null}
                      <span>{item.media_type === "video" ? "Video" : "Photo"}</span>
                      {item.duration_s ? <span>{formatDuration(item.duration_s)}</span> : null}
                    </div>
                    {item.events.length > 0 || item.tags.length > 0 ? (
                      <div className="media-chips">
                        {item.events.map((event) => (
                          <span key={`event-${event}`} className="chip chip-amber">
                            {event}
                          </span>
                        ))}
                        {item.tags
                          .filter((tag) => tag.label && !item.events.includes(tag.label))
                          .slice(0, 4)
                          .map((tag) => (
                            <span key={`${tag.kind}-${tag.label}`} className="chip chip-sage">
                              {tag.label}
                            </span>
                          ))}
                      </div>
                    ) : null}
                    {downloadEnabled && item.download_url ? (
                      <div className="public-card-foot">
                        <a
                          className="btn btn-secondary btn-sm"
                          href={item.download_url}
                          aria-label={`Download ${item.name}`}
                        >
                          Download
                        </a>
                      </div>
                    ) : null}
                  </div>
                </li>
              ))}
            </ul>
          ) : null}

          {loadMoreError ? (
            <p className="form-error" role="alert">
              {loadMoreError}
            </p>
          ) : null}
          {hasMore ? (
            <div className="public-load-more">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void loadMore()}
                disabled={loadingMore || searching}
              >
                {loadingMore ? "Loading more…" : "Load more"}
              </button>
            </div>
          ) : null}
        </main>
      ) : null}

      <footer className="public-footer">
        <span>Shared from the HMCC Film Library. Original files stay in Google Drive.</span>
        <span>This gallery shows only the items chosen by the person who shared it.</span>
      </footer>

      {selectedItem ? (
        <Dialog
          titleId="public-item-title"
          title={selectedItem.name}
          onClose={closeDetail}
          className="public-detail-dialog"
        >
          {detailLoading ? (
            <div className="viewer-state" role="status" aria-live="polite">
              <span className="spinner" aria-hidden="true" /> Loading item preview…
            </div>
          ) : null}
          {detailError ? (
            <div className="viewer-state viewer-error" role="alert">
              <p>Could not load this item.</p>
              <p className="field-help">{detailError}</p>
            </div>
          ) : null}
          {detailItem ? (
            <>
              <div
                className={`stage${detailItem.media_type === "video" ? "" : " is-photo"}`}
              >
                {detailItem.media_type === "video" ? (
                  <video
                    className="stage-media"
                    controls
                    preload="metadata"
                    src={detailItem.stream_url}
                    poster={detailItem.thumbnail_url || undefined}
                    aria-label={`Video: ${detailItem.name}`}
                  >
                    Your browser cannot play this video.
                  </video>
                ) : (
                  <img
                    className="stage-media"
                    src={detailItem.thumbnail_url || detailItem.stream_url}
                    alt={detailItem.name}
                  />
                )}
              </div>

              <div className="public-detail-meta">
                <div className="viewer-kicker">
                  {detailItem.capture_time ? (
                    <span>{formatDate(detailItem.capture_time)}</span>
                  ) : null}
                  <span className="chip chip-muted">
                    {detailItem.media_type === "video" ? "Video" : "Photo"}
                  </span>
                  {detailItem.duration_s ? (
                    <span>{formatDuration(detailItem.duration_s)}</span>
                  ) : null}
                  {detail?.size_bytes ? <span>{formatBytes(detail.size_bytes)}</span> : null}
                </div>

                {(detailItem.events.length > 0 || detailItem.people.length > 0) ? (
                  <div className="chips public-detail-chips">
                    {detailItem.events.map((event) => (
                      <span key={`detail-event-${event}`} className="chip chip-amber">
                        {event}
                      </span>
                    ))}
                    {detailItem.people.map((person) => (
                      <span key={`detail-person-${person}`} className="chip chip-sage">
                        {person}
                      </span>
                    ))}
                    {detailItem.speakers.map((speaker) => (
                      <span key={`detail-speaker-${speaker}`} className="chip chip-sage">
                        {speaker}
                      </span>
                    ))}
                    {detailItem.groups.map((group) => (
                      <span key={`detail-group-${group}`} className="chip chip-sage">
                        {group}
                      </span>
                    ))}
                  </div>
                ) : null}

                {detail && detail.annotations.length > 0 ? (
                  <div className="auto-block">
                    <div className="auto-head">
                      <h3 className="auto-title">Auto-generated description</h3>
                      <span className="auto-advisory">Advisory — auto-generated</span>
                    </div>
                    {detail.annotations.map((annotation) => (
                      <p key={annotation.id} className="auto-text">
                        {annotation.description}
                      </p>
                    ))}
                  </div>
                ) : null}

                <div className="viewer-actions public-detail-actions">
                  {downloadEnabled && detailItem.download_url ? (
                    <a
                      className="btn btn-primary btn-sm"
                      href={detailItem.download_url}
                      aria-label={`Download ${detailItem.name}`}
                    >
                      Download
                    </a>
                  ) : null}
                  <button type="button" className="btn btn-secondary btn-sm" onClick={closeDetail}>
                    Close item
                  </button>
                </div>
              </div>
            </>
          ) : null}
        </Dialog>
      ) : null}
    </div>
  );
}
