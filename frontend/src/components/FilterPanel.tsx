import type { FormEvent } from "react";
import type { Entity, TagFacet } from "../lib/types";

export interface LibraryFilters {
  personId: string;
  groupId: string;
  speakerId: string;
  eventTag: string;
  mediaType: "" | "photo" | "video";
  dateFrom: string;
  dateTo: string;
}

export const EMPTY_FILTERS: LibraryFilters = {
  personId: "",
  groupId: "",
  speakerId: "",
  eventTag: "",
  mediaType: "",
  dateFrom: "",
  dateTo: "",
};

interface FilterPanelProps {
  filters: LibraryFilters;
  onChange: (filters: LibraryFilters) => void;
  people: Entity[];
  groups: Entity[];
  speakers: Entity[];
  eventTags: TagFacet[];
  optionsLoading?: boolean;
  optionsError?: string | null;
  disabled?: boolean;
  onApply: () => void;
  onClear: () => void;
}

export function FilterPanel({
  filters,
  onChange,
  people,
  groups,
  speakers,
  eventTags,
  optionsLoading = false,
  optionsError = null,
  disabled = false,
  onApply,
  onClear,
}: FilterPanelProps) {
  const update = <K extends keyof LibraryFilters>(key: K, value: LibraryFilters[K]) => {
    onChange({ ...filters, [key]: value });
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (disabled) return;
    onApply();
  };

  const eventLabels = Array.from(new Set(eventTags.map((tag) => tag.label))).filter(Boolean);
  const hasFilters =
    Boolean(filters.personId) ||
    Boolean(filters.groupId) ||
    Boolean(filters.speakerId) ||
    Boolean(filters.eventTag) ||
    Boolean(filters.mediaType) ||
    Boolean(filters.dateFrom) ||
    Boolean(filters.dateTo);

  return (
    <form className="filter-panel" onSubmit={handleSubmit} aria-label="Filter library">
      <div className="filter-bar">
        <div className="filter-field">
          <label htmlFor="filter-person">Person</label>
          <select
            id="filter-person"
            className="filter-select"
            value={filters.personId}
            onChange={(event) => update("personId", event.target.value)}
            disabled={disabled || optionsLoading}
          >
            <option value="">All people</option>
            {people.map((entity) => (
              <option key={entity.id} value={entity.id}>
                {entity.name}
              </option>
            ))}
          </select>
        </div>

        <div className="filter-field">
          <label htmlFor="filter-group">Ministry group</label>
          <select
            id="filter-group"
            className="filter-select"
            value={filters.groupId}
            onChange={(event) => update("groupId", event.target.value)}
            disabled={disabled || optionsLoading}
          >
            <option value="">All groups</option>
            {groups.map((entity) => (
              <option key={entity.id} value={entity.id}>
                {entity.name}
              </option>
            ))}
          </select>
        </div>

        <div className="filter-field">
          <label htmlFor="filter-speaker">Speaker</label>
          <select
            id="filter-speaker"
            className="filter-select"
            value={filters.speakerId}
            onChange={(event) => update("speakerId", event.target.value)}
            disabled={disabled || optionsLoading}
          >
            <option value="">All speakers</option>
            {speakers.map((entity) => (
              <option key={entity.id} value={entity.id}>
                {entity.name}
              </option>
            ))}
          </select>
        </div>

        <div className="filter-field">
          <label htmlFor="filter-event">Event</label>
          <select
            id="filter-event"
            className="filter-select"
            value={filters.eventTag}
            onChange={(event) => update("eventTag", event.target.value)}
            disabled={disabled || optionsLoading}
          >
            <option value="">All events</option>
            {eventLabels.map((label) => (
              <option key={label} value={label}>
                {label}
              </option>
            ))}
          </select>
        </div>

        <div className="filter-field">
          <label htmlFor="filter-media-type">Media type</label>
          <select
            id="filter-media-type"
            className="filter-select"
            value={filters.mediaType}
            onChange={(event) => update("mediaType", event.target.value as LibraryFilters["mediaType"])}
            disabled={disabled}
          >
            <option value="">All media</option>
            <option value="photo">Photos</option>
            <option value="video">Videos</option>
          </select>
        </div>

        <div className="filter-field">
          <label htmlFor="filter-date-from">From</label>
          <input
            id="filter-date-from"
            className="filter-select filter-date"
            type="date"
            value={filters.dateFrom}
            onChange={(event) => update("dateFrom", event.target.value)}
            disabled={disabled}
          />
        </div>

        <div className="filter-field">
          <label htmlFor="filter-date-to">To</label>
          <input
            id="filter-date-to"
            className="filter-select filter-date"
            type="date"
            value={filters.dateTo}
            onChange={(event) => update("dateTo", event.target.value)}
            disabled={disabled}
          />
        </div>

        <div className="filter-actions">
          <button className="btn btn-secondary btn-sm" type="submit" disabled={disabled}>
            Apply filters
          </button>
          <button
            className="btn btn-ghost btn-sm"
            type="button"
            onClick={onClear}
            disabled={disabled || !hasFilters}
          >
            Clear filters
          </button>
        </div>
      </div>
      {optionsError ? (
        <p className="inline-error" role="alert">
          Some filter options could not be loaded: {optionsError}
        </p>
      ) : null}
    </form>
  );
}
