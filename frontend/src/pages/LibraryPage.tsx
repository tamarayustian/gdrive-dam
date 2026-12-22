import { useCallback, useEffect, useRef, useState } from "react";
import { useAuth } from "../auth/AuthContext";
import { AppHeader } from "../components/AppHeader";
import { BulkTagBar } from "../components/BulkTagBar";
import { EMPTY_FILTERS, FilterPanel, type LibraryFilters } from "../components/FilterPanel";
import { MediaGrid } from "../components/MediaGrid";
import { SearchBar } from "../components/SearchBar";
import { api } from "../lib/api";
import { errorMessage } from "../lib/format";
import type {
  Entity,
  SearchRequest,
  SearchResponse,
  TagFacet,
} from "../lib/types";
import { ItemViewer } from "./ItemViewer";

const PER_PAGE = 24;

interface EntityOptions {
  person: Entity[];
  speaker: Entity[];
  ministry_group: Entity[];
}

const EMPTY_ENTITIES: EntityOptions = {
  person: [],
  speaker: [],
  ministry_group: [],
};

function buildSearchRequest(
  queryText: string,
  filters: LibraryFilters,
  page: number,
): SearchRequest {
  const payload: SearchRequest = { page, per_page: PER_PAGE };
  const cleanedQuery = queryText.trim();
  if (cleanedQuery) payload.q = cleanedQuery;
  if (filters.personId) payload.person_ids = [filters.personId];
  if (filters.speakerId) payload.speaker_ids = [filters.speakerId];
  if (filters.groupId) payload.ministry_group_ids = [filters.groupId];
  if (filters.eventTag) payload.event_tags = [filters.eventTag];
  if (filters.mediaType) payload.media_type = filters.mediaType;
  if (filters.dateFrom) payload.date_from = `${filters.dateFrom}T00:00:00.000Z`;
  if (filters.dateTo) payload.date_to = `${filters.dateTo}T23:59:59.999Z`;
  return payload;
}

export function LibraryPage() {
  const { capabilities } = useAuth();
  const canEdit = capabilities?.edit_library === true;
  const canUseLibrary = capabilities?.use_library !== false;

  const [searchText, setSearchText] = useState("");
  const [filters, setFilters] = useState<LibraryFilters>(EMPTY_FILTERS);
  const [entities, setEntities] = useState<EntityOptions>(EMPTY_ENTITIES);
  const [eventTags, setEventTags] = useState<TagFacet[]>([]);
  const [optionsLoading, setOptionsLoading] = useState(true);
  const [optionsError, setOptionsError] = useState<string | null>(null);

  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [viewerId, setViewerId] = useState<string | null>(null);

  const requestSeq = useRef(0);
  // Only successful searches update the applied query/filters/page; live draft
  // inputs and stale/failed requests must never affect a later bulk refresh.
  const appliedSearchRef = useRef<{
    queryText: string;
    filters: LibraryFilters;
    page: number;
  }>({ queryText: "", filters: EMPTY_FILTERS, page: 1 });

  const executeSearch = useCallback(
    async (
      queryText: string,
      nextFilters: LibraryFilters,
      nextPage: number,
      options: { keepSelection?: boolean } = {},
    ) => {
      const seq = ++requestSeq.current;
      setLoading(true);
      setError(null);
      if (!options.keepSelection) setSelectedIds([]);
      try {
        const payload = buildSearchRequest(queryText, nextFilters, nextPage);
        const result = await api.search(payload);
        if (seq !== requestSeq.current) return;
        const safeResult: SearchResponse = result ?? {
          items: [],
          total: 0,
          page: nextPage,
          per_page: PER_PAGE,
        };
        const resultPage = safeResult.page || nextPage;
        setResponse(safeResult);
        setPage(resultPage);
        appliedSearchRef.current = {
          queryText,
          filters: { ...nextFilters },
          page: resultPage,
        };
      } catch (caught) {
        if (seq !== requestSeq.current) return;
        setError(errorMessage(caught));
      } finally {
        if (seq === requestSeq.current) setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    void executeSearch("", EMPTY_FILTERS, 1);

    const controller = new AbortController();
    const loadOptions = async () => {
      setOptionsLoading(true);
      setOptionsError(null);
      const results = await Promise.allSettled([
        api.listEntities("person", controller.signal),
        api.listEntities("speaker", controller.signal),
        api.listEntities("ministry_group", controller.signal),
        api.listTags("event", controller.signal),
      ]);
      if (controller.signal.aborted) return;
      const nextEntities: EntityOptions = {
        person: [],
        speaker: [],
        ministry_group: [],
      };
      let nextEventTags: TagFacet[] = [];
      let firstError: string | null = null;

      const [peopleResult, speakerResult, groupResult, tagsResult] = results;
      if (peopleResult.status === "fulfilled") {
        nextEntities.person = peopleResult.value?.entities ?? [];
      } else {
        firstError = firstError ?? errorMessage(peopleResult.reason);
      }
      if (speakerResult.status === "fulfilled") {
        nextEntities.speaker = speakerResult.value?.entities ?? [];
      } else {
        firstError = firstError ?? errorMessage(speakerResult.reason);
      }
      if (groupResult.status === "fulfilled") {
        nextEntities.ministry_group = groupResult.value?.entities ?? [];
      } else {
        firstError = firstError ?? errorMessage(groupResult.reason);
      }
      if (tagsResult.status === "fulfilled") {
        nextEventTags = tagsResult.value?.tags ?? [];
      } else {
        firstError = firstError ?? errorMessage(tagsResult.reason);
      }

      setEntities(nextEntities);
      setEventTags(nextEventTags);
      setOptionsError(firstError);
      setOptionsLoading(false);
    };
    void loadOptions();

    return () => controller.abort();
  }, [executeSearch]);

  const closeViewer = useCallback(() => setViewerId(null), []);

  const handleBulkApplied = useCallback(async () => {
    const applied = appliedSearchRef.current;
    await executeSearch(applied.queryText, applied.filters, applied.page, {
      keepSelection: true,
    });
  }, [executeSearch]);

  const toggleSelect = useCallback((id: string) => {
    setSelectedIds((previous) =>
      previous.includes(id) ? previous.filter((value) => value !== id) : [...previous, id],
    );
  }, []);

  const handleSearchSubmit = () => {
    void executeSearch(searchText, filters, 1);
  };

  const handleApplyFilters = () => {
    void executeSearch(searchText, filters, 1);
  };

  const handleClearFilters = () => {
    setFilters(EMPTY_FILTERS);
    void executeSearch(searchText, EMPTY_FILTERS, 1);
  };

  const handlePageChange = (nextPage: number) => {
    const applied = appliedSearchRef.current;
    void executeSearch(applied.queryText, applied.filters, nextPage);
  };

  if (!canUseLibrary) {
    return null;
  }

  const items = response?.items ?? [];
  const total = response?.total ?? 0;
  const totalPages = response ? Math.max(1, Math.ceil(response.total / (response.per_page || PER_PAGE))) : 1;
  const allEntities = [...entities.person, ...entities.speaker, ...entities.ministry_group];

  return (
    <>
      <AppHeader />
      <main
        id="main-content"
        className={`page${canEdit && selectedIds.length > 0 ? " has-batch" : ""}`}
      >
        <div className="page-head">
          <div className="page-head-copy">
            <p className="page-kicker">HMCC Film Library</p>
            <h1 className="page-title">Film Library</h1>
            <p className="page-lede">
              Search the church’s photo and video archive in plain language, narrow it
              with people and events, then tag a selection for later.
            </p>
          </div>
          <div className="page-head-actions">
            <span className="note-pill">Original files stay in Google Drive</span>
          </div>
        </div>

        <section className="search-band" aria-label="Search the library">
          <div className="search-copy">
            <p className="search-eyebrow">Search the archive</p>
            <h2 className="search-band-title">Find a moment in the archive</h2>
            <p className="search-sub">
              Try a scene, a feeling, a person, or an event — for example, “baptism
              by candlelight” or “youth camp worship”.
            </p>
            <SearchBar
              value={searchText}
              onChange={setSearchText}
              onSubmit={handleSearchSubmit}
              loading={loading}
            />
          </div>
        </section>

        <FilterPanel
          filters={filters}
          onChange={setFilters}
          people={entities.person}
          groups={entities.ministry_group}
          speakers={entities.speaker}
          eventTags={eventTags}
          optionsLoading={optionsLoading}
          optionsError={optionsError}
          disabled={loading && !response}
          onApply={handleApplyFilters}
          onClear={handleClearFilters}
        />

        <div className="results-head">
          <div>
            <h2 className="results-title">Results</h2>
            <p className="results-sub" role="status" aria-live="polite">
              {loading && !response
                ? "Searching the library…"
                : response
                  ? `${total} ${total === 1 ? "result" : "results"}${totalPages > 1 ? ` · page ${page} of ${totalPages}` : ""}`
                  : ""}
            </p>
          </div>
          {canEdit && selectedIds.length > 0 ? (
            <div className="results-tools">
              <span className="chip chip-amber">{selectedIds.length} selected</span>
            </div>
          ) : null}
        </div>

        {error ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">Search could not be completed</p>
              <p className="error-copy">{error}</p>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleSearchSubmit}
            >
              Retry search
            </button>
          </div>
        ) : null}

        {loading && !response ? (
          <div className="skeleton-grid" aria-hidden="true">
            {Array.from({ length: 8 }).map((_, index) => (
              <div key={index} className="skeleton-card">
                <div className="skeleton skeleton-poster" />
                <div className="skeleton skeleton-line" />
                <div className="skeleton skeleton-line wide" />
                <div className="skeleton skeleton-line short" />
              </div>
            ))}
          </div>
        ) : null}

        {response && items.length === 0 && !loading ? (
          <div className="empty-state">
            <div className="empty-icon" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24">
                <circle cx="10.5" cy="10.5" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.7" />
                <path d="m15.5 15.5 4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
              </svg>
            </div>
            <h3 className="empty-title">No media matches this search</h3>
            <p className="empty-copy">
              Try a simpler description, remove a filter, or search for an event or
              person by name.
            </p>
            <div className="empty-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleClearFilters}
              >
                Clear filters
              </button>
            </div>
          </div>
        ) : null}

        {response && items.length > 0 ? (
          <div aria-busy={loading}>
            <MediaGrid
              items={items}
              selectedIds={selectedIds}
              selectable={canEdit}
              onToggleSelect={toggleSelect}
              onOpen={setViewerId}
            />
            {totalPages > 1 ? (
              <nav className="pagination" aria-label="Result pages">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => handlePageChange(page - 1)}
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
                  onClick={() => handlePageChange(page + 1)}
                  disabled={loading || page >= totalPages}
                >
                  Next page
                </button>
              </nav>
            ) : null}
          </div>
        ) : null}
      </main>

      {canEdit && selectedIds.length > 0 ? (
        <BulkTagBar
          selectedIds={selectedIds}
          entities={allEntities}
          onClearSelection={() => setSelectedIds([])}
          onApplied={handleBulkApplied}
        />
      ) : null}

      {viewerId ? <ItemViewer itemId={viewerId} onClose={closeViewer} /> : null}
    </>
  );
}
